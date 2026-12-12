"""Evaluate frozen TransNiche rankings on lockbox / external tumours (PRESPECIFIED_TRANSNICHE.md).

    python scripts/transniche/evaluate.py --fit DIR/train_fit.pkl --effects DIR --out DIR [--label lockbox]
"""
import argparse, glob, json, os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nichetarget import transniche as T  # noqa: E402
from fit_train import meta_features, single_features, qc_ok, N_TOP  # noqa: E402


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True)
    ap.add_argument("--effects", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="lockbox")
    ap.add_argument("--h2", action="store_true", help="also run H2 (needs >= 3 tumours)")
    ap.add_argument("--nospill-fit", default=None, help="train_fit pickle-free npz with M3-nospill ranking (S2)")
    ap.add_argument("--outcome", default=None, help="split.tsv for S6 (pCR vs RD)")
    a = ap.parse_args()
    F = pickle.load(open(a.fit, "rb"))
    U, rank = F["U"], F["rank"]
    paths = sorted(glob.glob(os.path.join(a.effects, "*.npz")))
    E, infos = [], []
    for p in paths:
        info = json.load(open(p.replace(".npz", ".json")))
        info["qc_pass"] = qc_ok(info)
        infos.append(info)
        if info["qc_pass"]:
            E.append(dict(np.load(p, allow_pickle=True)))
    names = [i["gsm"] for i in infos if i["qc_pass"]]
    # map universe genes into each tumour (external panels may lack some genes -> NaN, counted as not replicated)
    rep = []
    for e in E:
        pos = {g: k for k, g in enumerate(e["genes"])}
        b = np.full((len(U), 5), np.nan)
        s = np.full((len(U), 5), np.nan)
        for k, g in enumerate(U):
            if g in pos:
                b[k], s[k] = e["beta"][pos[g]], e["se"][pos[g]]
        r = (b > 0) & (norm.sf(b / s) < 0.05)
        rep.append(r.reshape(-1))
    rep = np.stack(rep, 1)  # pairs x tumours
    rows = []
    for j, nm in enumerate(names):
        row = {"tumour": nm, "chance": rep[:, j].mean()}
        for m, r in rank.items():
            if m == "M0":
                row["M0"] = float(np.median([rep[rr, j].mean() for rr in r]))
            else:
                row[m] = rep[r, j].mean()
        rows.append(row)
    if a.nospill_fit:
        ns = np.load(a.nospill_fit)
        for row, j in zip(rows, range(len(names))):
            row["M3_nospill"] = rep[ns["top_M3"], j].mean()
            row["M2_nospill"] = rep[ns["top_M2"], j].mean()
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, f"replication_rate_{a.label}.csv"), index=False)
    res = {"label": a.label, "n_tumours": len(names), "qc": {i["gsm"]: i["qc_pass"] for i in infos},
           "median_rate": {c: float(df[c].median()) for c in df.columns if c != "tumour"}}
    tests = {}
    for m in ["M3", "M4"]:
        d = df[m] - df["M2"]
        p = wilcoxon(df[m], df["M2"], alternative="greater", zero_method="wilcox").pvalue if (d != 0).any() else 1.0
        tests[f"{m}_vs_M2"] = {"median_diff": float(d.median()), "n_better": int((d > 0).sum()),
                               "n_worse": int((d < 0).sum()), "p": float(p)}
    for m in ["M0", "M1", "M2", "M3", "M4", "M4_noLLM"]:
        d = df[m] - df["chance"]
        tests[f"{m}_vs_chance"] = {"median_diff": float(d.median()),
                                   "p": float(wilcoxon(df[m], df["chance"], alternative="greater").pvalue)}
    for m1, m2 in [("M3", "M0"), ("M3", "M1"), ("M4", "M4_noLLM"), ("M4", "M3")]:
        d = df[m1] - df[m2]
        tests[f"{m1}_vs_{m2}"] = {"median_diff": float(d.median()),
                                  "p_two_sided": float(wilcoxon(df[m1], df[m2]).pvalue) if (d != 0).any() else 1.0}

    # ---- H2: single-tumour deployment
    if a.h2 and len(E) >= 3:
        # priors from all Train-T tumours (pair-level, recomputed from stored B,S)
        sc = T.transniche_score(F["B"], F["S"])
        prior = pd.DataFrame({"mu": sc["mu"], "tau": np.sqrt(sc["tau2"]), "I2": sc["I2"], "pred_prob": sc["pred_prob"]})
        h2rows = []
        for j, e in enumerate(E):
            pos = {g: k for k, g in enumerate(e["genes"])}
            have = np.array([g in pos for g in U])
            ej = {k: np.full((len(U),) + e[k].shape[1:], np.nan) for k in ("beta", "se", "mean_mal", "det_mal",
                                                                         "specificity", "gamma")}
            for k in ej:
                ej[k][have] = e[k][[pos[g] for g in U[have]]]
            df_j = single_features(ej, np.arange(len(U)), prior, F["gpcs"])
            z = df_j["z_j"].values
            top = T.top_n(z, N_TOP)
            others = [t for t in range(len(E)) if t != j]
            lab = (rep[:, others].mean(1) >= 0.5)[top]
            if lab.sum() == 0 or lab.all():
                h2rows.append({"tumour": names[j], "n_pos": int(lab.sum()), "auc_z": np.nan, "auc_ai": np.nan,
                               "auc_ai_noLLM": np.nan, "auc_prior": np.nan})
                continue
            X = df_j.iloc[top]
            h2rows.append({"tumour": names[j], "n_pos": int(lab.sum()),
                           "auc_z": roc_auc_score(lab, z[top]),
                           "auc_ai": roc_auc_score(lab, F["h2"].predict_proba(X)[:, 1]),
                           "auc_ai_noLLM": roc_auc_score(lab, F["h2n"].predict_proba(X[F["cols_h2n"]])[:, 1]),
                           "auc_prior": roc_auc_score(lab, X["prior_pred"].values)})
        h2 = pd.DataFrame(h2rows)
        h2.to_csv(os.path.join(a.out, f"h2_auc_{a.label}.csv"), index=False)
        ok = h2.dropna()
        d = ok["auc_ai"] - ok["auc_z"]
        tests["H2_ai_vs_z"] = {"n": int(len(ok)), "median_auc_ai": float(ok["auc_ai"].median()),
                               "median_auc_z": float(ok["auc_z"].median()), "median_diff": float(d.median()),
                               "p": float(wilcoxon(ok["auc_ai"], ok["auc_z"], alternative="greater").pvalue)}
        tests["H2_ai_vs_prior"] = {"median_auc_prior": float(ok["auc_prior"].median()),
                                   "p_two_sided": float(wilcoxon(ok["auc_ai"], ok["auc_prior"]).pvalue)}
        tests["H2_ai_vs_noLLM"] = {"median_auc_noLLM": float(ok["auc_ai_noLLM"].median()),
                                   "p_two_sided": float(wilcoxon(ok["auc_ai"], ok["auc_ai_noLLM"]).pvalue)}
    if a.nospill_fit:
        for m in ("M3", "M2"):
            d = df[m] - df[m + "_nospill"]
            tests[f"S2_{m}_vs_{m}_nospill"] = {"median_diff": float(d.median()),
                                               "p_two_sided": float(wilcoxon(df[m], df[m + "_nospill"]).pvalue)
                                               if (d != 0).any() else 1.0}
    # S6 (exploratory): per-tumour mean beta of the M3 top-50 vs outcome
    if a.outcome:
        oc = {l.split("\t")[0]: l.split("\t")[2] for l in open(a.outcome).read().splitlines()[1:]}
        from scipy.stats import mannwhitneyu
        top = rank["M3"]
        mb = []
        for e in E:
            pos = {g: k for k, g in enumerate(e["genes"])}
            vals = [e["beta"][pos[g], T.AXES.index(ax)] for g, ax in
                    zip(np.repeat(U, 5)[top], np.tile(T.AXES, len(U))[top]) if g in pos]
            mb.append(np.nanmean(vals))
        lab = np.array([oc.get(n, "NA") for n in names])
        x, y = np.array(mb)[lab == "pCR"], np.array(mb)[lab == "RD"]
        if len(x) and len(y):
            tests["S6_meanbeta_pCR_vs_RD"] = {"median_pCR": float(np.median(x)), "median_RD": float(np.median(y)),
                                              "p_two_sided": float(mannwhitneyu(x, y).pvalue)}
    prim = [k for k in ("M3_vs_M2", "M4_vs_M2", "H2_ai_vs_z") if k in tests]
    for k, p in zip(prim, holm([tests[k]["p"] for k in prim])):
        tests[k]["p_holm"] = float(p)
        tests[k]["supported"] = bool(p < 0.05 and tests[k]["median_diff"] > 0)
    res["tests"] = tests
    json.dump(res, open(os.path.join(a.out, f"endpoints_{a.label}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
