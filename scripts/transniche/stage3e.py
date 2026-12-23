"""Stage 3e (PRESPECIFIED_STAGE3E.md): can a ranking aimed at the evaluation metric
beat the 22-patient fixed-effect meta-analysis?

    python scripts/transniche/stage3e.py --fit work/fit/train_fit.pkl --effects work/effects --out DIR
"""
import argparse, glob, json, os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fit_train import qc_ok  # noqa: E402

N_TOP = 50
ZC = norm.isf(0.05)  # 1.645


def dl_meta(b, s):
    """DerSimonian-Laird over axis=1 (tumours), NaN-aware. Returns mu, tau2, z_fixed, sbar."""
    w = 1.0 / s ** 2
    ok = np.isfinite(b) & np.isfinite(s) & (s > 0)
    w = np.where(ok, w, 0.0)
    bb = np.where(ok, b, 0.0)
    sw = w.sum(1)
    mu_f = (w * bb).sum(1) / sw
    Q = (w * (bb - mu_f[:, None]) ** 2 * ok).sum(1)
    k = ok.sum(1)
    c = sw - (w ** 2).sum(1) / sw
    tau2 = np.maximum(0.0, (Q - (k - 1)) / np.where(c > 0, c, np.nan))
    tau2 = np.nan_to_num(tau2)
    z_f = mu_f * np.sqrt(sw)
    wr = 1.0 / (s ** 2 + tau2[:, None])
    wr = np.where(ok, wr, 0.0)
    mu_r = (wr * bb).sum(1) / wr.sum(1)
    sbar = np.exp(np.where(ok, np.log(np.where(ok, s, 1.0)), 0.0).sum(1) / np.maximum(k, 1))
    return mu_r, tau2, z_f, sbar


def rank_candidates(b, s):
    """Scores for C1..C4 from training betas/ses (pairs x tumours)."""
    mu, tau2, z_f, sbar = dl_meta(b, s)
    c1 = z_f
    c2 = norm.cdf((mu - ZC * sbar) / np.sqrt(tau2 + sbar ** 2))
    with np.errstate(invalid="ignore"):
        hit = (b > 0) & (norm.sf(b / s) < 0.05)
    c3 = np.nanmean(np.where(np.isfinite(b), hit, np.nan), 1)
    pr = lambda v: pd.Series(v).rank(pct=True).values
    c3t = c3 + 1e-9 * pr(c1)  # ties broken by the fixed-effect z
    c4 = (pr(c2) + pr(c3t)) / 2
    return {"C1": c1, "C2": c2, "C3": c3t, "C4": c4}


def top(v, n=N_TOP):
    return np.argsort(-v, kind="stable")[:n]


def load(effects, sub):
    out = []
    for p in sorted(glob.glob(os.path.join(effects, sub, "*.npz"))):
        info = json.load(open(p.replace(".npz", ".json")))
        if qc_ok(info):
            out.append((info["gsm"], dict(np.load(p, allow_pickle=True))))
    return out


def rep_matrix(E, U, axes=5):
    R = []
    for _, e in E:
        pos = {g: k for k, g in enumerate(e["genes"])}
        bb = np.full((len(U), axes), np.nan)
        ss = np.full((len(U), axes), np.nan)
        for k, g in enumerate(U):
            if g in pos:
                bb[k], ss[k] = e["beta"][pos[g]], e["se"][pos[g]]
        with np.errstate(invalid="ignore"):
            R.append(((bb > 0) & (norm.sf(bb / ss) < 0.05)).reshape(-1))
    return np.stack(R, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True); ap.add_argument("--effects", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F = pickle.load(open(a.fit, "rb"))
    U, B, S = F["U"], F["B"], F["S"]
    res = {}

    # ---------- selection on the training tumours only (leave-one-tumour-out)
    Etr = load(a.effects, "train")
    Rtr = rep_matrix(Etr, U)
    assert Rtr.shape[1] == B.shape[1], (Rtr.shape, B.shape)
    loo = {c: [] for c in ("C1", "C2", "C3", "C4")}
    for j in range(B.shape[1]):
        keep = [t for t in range(B.shape[1]) if t != j]
        sc = rank_candidates(B[:, keep], S[:, keep])
        for c, v in sc.items():
            loo[c].append(float(Rtr[top(v), j].mean()))
    res["loo_train"] = {c: {"median": float(np.median(v)), "mean": float(np.mean(v))} for c, v in loo.items()}
    pd.DataFrame(loo, index=[n for n, _ in Etr]).to_csv(os.path.join(a.out, "stage3e_loo_train.csv"))
    meds = {c: np.median(v) for c, v in loo.items()}
    best = max(meds, key=lambda c: meds[c])
    close = [c for c in ("C1", "C2", "C3", "C4") if meds[c] >= meds[best] - 0.01]
    m5 = close[0] if close else best
    res["selected_M5"] = m5
    res["selection_note"] = f"highest LOO median {best} ({meds[best]:.3f}); within 1 pt: {close}; chosen {m5}"
    print("LOO medians:", {c: round(v, 3) for c, v in meds.items()}, "-> M5 =", m5)

    # ---------- confirmatory, on the full 22 training tumours
    sc_full = rank_candidates(B, S)
    t_m5, t_m2 = top(sc_full[m5]), top(sc_full["C1"])
    tests = {}
    for label, sub in (("lockbox", "lockbox"), ("external", "external")):
        E = load(a.effects, sub)
        R = rep_matrix(E, U)
        df = pd.DataFrame({"tumour": [n for n, _ in E], "M5": R[t_m5].mean(0), "M2": R[t_m2].mean(0),
                           "chance": R.mean(0)})
        df.to_csv(os.path.join(a.out, f"stage3e_{label}.csv"), index=False)
        d = df["M5"] - df["M2"]
        p = float(wilcoxon(df["M5"], df["M2"], alternative="greater").pvalue) if (d != 0).any() else 1.0
        tests[label] = {"n": len(df), "median_M5": float(df["M5"].median()), "median_M2": float(df["M2"].median()),
                        "median_chance": float(df["chance"].median()), "median_diff": float(d.median()),
                        "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum()), "p": p}
    ps = [tests["lockbox"]["p"], tests["external"]["p"]]
    o = np.argsort(ps); run = 0.0; adj = [0.0, 0.0]
    for r, i in enumerate(o):
        run = max(run, min(1.0, (2 - r) * ps[i])); adj[i] = run
    for k, pa in zip(("lockbox", "external"), adj):
        tests[k]["p_holm"] = float(pa)
        tests[k]["supported"] = bool(pa < 0.05 and tests[k]["median_diff"] > 0)
    res["confirmatory"] = tests
    res["overlap_M5_M2_top50"] = int(len(set(t_m5.tolist()) & set(t_m2.tolist())))
    pairs = [(U[i // 5], ["fibroblast", "myeloid", "tnk", "bplasma", "endothelial"][i % 5]) for i in t_m5]
    res["M5_top50"] = [f"{g}:{x}" for g, x in pairs]
    json.dump(res, open(os.path.join(a.out, "stage3e_results.json"), "w"), indent=1)
    print(json.dumps(res["confirmatory"], indent=1))


if __name__ == "__main__":
    main()
