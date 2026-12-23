"""Stage 3g (PRESPECIFIED_STAGE3G.md): the cross-patient test repeated in six NSCLC patients.

    python scripts/transniche/stage3g.py --effects DIR --out DIR
"""
import argparse, glob, json, os, pickle, sys
import numpy as np, pandas as pd
from scipy.stats import norm, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from fit_train import qc_ok  # noqa: E402

AXES = ["fibroblast", "myeloid", "tnk", "bplasma", "endothelial"]
N_TOP = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effects", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--breast-fit", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E, names, qc = [], [], {}
    for p in sorted(glob.glob(os.path.join(a.effects, "*.npz"))):
        info = json.load(open(p.replace(".npz", ".json")))
        qc[info["gsm"]] = qc_ok(info)
        if qc[info["gsm"]]:
            E.append(dict(np.load(p, allow_pickle=True))); names.append(info["gsm"])
    res = {"qc": qc, "n_tumours": len(E), "tumours": names}
    # universe: detected in >=10% of malignant cells in at least half the tumours
    det = {}
    for e in E:
        for g, d in zip(e["genes"], e["det_mal"]):
            det.setdefault(g, []).append(d >= 0.10)
    U = np.array(sorted(g for g, v in det.items() if sum(v) >= len(E) / 2 and len(v) == len(E)))
    res["n_universe_genes"] = int(len(U)); res["n_pairs"] = int(len(U) * 5)
    if len(U) < 200:
        res["not_evaluable"] = "universe smaller than 200 genes"
        json.dump(res, open(os.path.join(a.out, "stage3g_results.json"), "w"), indent=1); print(json.dumps(res, indent=1)); return
    B = np.full((len(U) * 5, len(E)), np.nan); S = B.copy()
    for j, e in enumerate(E):
        pos = {g: k for k, g in enumerate(e["genes"])}
        b = np.full((len(U), 5), np.nan); s = b.copy()
        for k, g in enumerate(U):
            if g in pos:
                b[k], s[k] = e["beta"][pos[g]], e["se"][pos[g]]
        B[:, j], S[:, j] = b.reshape(-1), s.reshape(-1)
    with np.errstate(invalid="ignore"):
        REP = (B > 0) & (norm.sf(B / S) < 0.05)
    REP = np.where(np.isfinite(B), REP, False)

    def fixed(cols):
        w = np.where(np.isfinite(B[:, cols]) & (S[:, cols] > 0), 1.0 / S[:, cols] ** 2, 0.0)
        mu = (w * np.nan_to_num(B[:, cols])).sum(1) / np.where(w.sum(1) > 0, w.sum(1), np.nan)
        return np.nan_to_num(mu * np.sqrt(w.sum(1)), nan=-np.inf)

    top = lambda v: np.argsort(-v, kind="stable")[:N_TOP]
    rows = []
    for j in range(len(E)):
        others = [t for t in range(len(E)) if t != j]
        m2 = REP[top(fixed(others)), j].mean()
        m0 = float(np.median([REP[top(fixed([i])), j].mean() for i in others]))
        z_own = fixed([j])
        tj = top(z_own)
        lab = REP[:, others].mean(1)[tj] >= 0.5
        auc_z = auc_p = np.nan
        if 0 < lab.sum() < len(lab):
            auc_z = roc_auc_score(lab, z_own[tj]); auc_p = roc_auc_score(lab, fixed(others)[tj])
        rows.append({"tumour": names[j], "M2": m2, "M0": m0, "chance": REP[:, j].mean(),
                     "n_pos": int(lab.sum()), "auc_own_z": auc_z, "auc_prior": auc_p})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "stage3g_lung.csv"), index=False)
    t = {}
    d = df["M2"] - df["M0"]
    t["H5a_M2_vs_M0"] = {"median_M2": float(df["M2"].median()), "median_M0": float(df["M0"].median()),
                         "median_chance": float(df["chance"].median()), "median_diff": float(d.median()),
                         "n_better": int((d > 0).sum()),
                         "p": float(wilcoxon(df["M2"], df["M0"], alternative="greater").pvalue)}
    ok = df.dropna(subset=["auc_own_z", "auc_prior"])
    t["H5b_prior_vs_own_z"] = {"n": len(ok), "median_prior": float(ok["auc_prior"].median()),
                               "median_own_z": float(ok["auc_own_z"].median()),
                               "p": float(wilcoxon(ok["auc_prior"], ok["auc_own_z"], alternative="greater").pvalue)
                               if len(ok) >= 3 else 1.0}
    ps = [t["H5a_M2_vs_M0"]["p"], t["H5b_prior_vs_own_z"]["p"]]
    o = np.argsort(ps); run = 0.0; adj = [0.0, 0.0]
    for r, i in enumerate(o):
        run = max(run, min(1.0, (2 - r) * ps[i])); adj[i] = run
    for k, pa in zip(("H5a_M2_vs_M0", "H5b_prior_vs_own_z"), adj):
        t[k]["p_holm"] = float(pa); t[k]["supported"] = bool(pa < 0.05 and t[k].get("median_diff", 1) > 0 or
                                                             (pa < 0.05 and k == "H5b_prior_vs_own_z"))
    # secondary: do the breast top-50 pairs replicate in lung?
    if a.breast_fit and os.path.exists(a.breast_fit):
        F = pickle.load(open(a.breast_fit, "rb"))
        ub = list(F["U"]); idx = {(g, ax) for g, ax in
                                  [(ub[i // 5], AXES[i % 5]) for i in F["rank"]["M2"]]}
        kk = [k * 5 + AXES.index(ax) for k, g in enumerate(U) for ax in AXES if (g, ax) in idx]
        t["breast_top50_in_lung"] = {"n_pairs_present": len(kk),
                                     "median_rate": float(np.median(REP[kk].mean(0))) if kk else None,
                                     "median_chance": float(df["chance"].median())}
    res["tests"] = t
    json.dump(res, open(os.path.join(a.out, "stage3g_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
