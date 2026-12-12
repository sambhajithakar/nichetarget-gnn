"""Post hoc analyses (NOT pre-specified; run after the lockbox results): heterogeneity atlas (S1), malignant
specificity of top lists (D6), replication restricted to malignant-specific genes, expression-stratified check.

    python scripts/transniche/posthoc.py --fit train_fit.pkl --train DIR --lockbox DIR --scores train_pair_scores.csv.gz --out DIR
"""
import argparse, glob, json, os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon, spearmanr, false_discovery_control
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nichetarget import transniche as T  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("fit", "train", "lockbox", "scores", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
F = pickle.load(open(a.fit, "rb"))
U = F["U"]
t = pd.read_csv(a.scores)
sp, mm = [], []
for g in F["train_gsm"]:
    e = np.load(os.path.join(a.train, g + ".npz"), allow_pickle=True)
    pos = {x: k for k, x in enumerate(e["genes"])}
    i = [pos[x] for x in U]
    sp.append(e["specificity"][i]); mm.append(e["mean_mal"][i])
ps = np.repeat(np.nanmedian(np.stack(sp, 1), 1), 5)
pm = np.repeat(np.nanmean(np.stack(mm, 1), 1), 5)
Bl, Sl = [], []
for p in sorted(glob.glob(os.path.join(a.lockbox, "*.npz"))):
    e = np.load(p, allow_pickle=True)
    pos = {g: k for k, g in enumerate(e["genes"])}
    b = np.full((len(U), 5), np.nan); s = b.copy()
    for k, g in enumerate(U):
        if g in pos:
            b[k], s[k] = e["beta"][pos[g]], e["se"][pos[g]]
    Bl.append(b.reshape(-1)); Sl.append(s.reshape(-1))
Bl, Sl = np.stack(Bl, 1), np.stack(Sl, 1)
rep = (Bl > 0) & (norm.sf(Bl / Sl) < 0.05)
sign = Bl > 0
out = {}
# S1 heterogeneity atlas
q = false_discovery_control(norm.sf(t.z_pooled.values))
sig = q < 0.05
out["S1"] = {"pairs": int(len(t)), "pooled_bh_sig": int(sig.sum()),
             "pooled_sig_with_pred_prob_below_0.8": int((sig & (t.pred_prob < 0.8)).sum()),
             "pooled_sig_with_I2_above_0.75": int((sig & (t.I2 > 0.75)).sum()),
             "median_I2": float(t.I2.median()), "frac_I2_above_0.75": float((t.I2 > 0.75).mean()),
             "pairs_pred_prob_above_0.8": int((t.pred_prob > 0.8).sum())}
# whole-ranking agreement train -> lockbox
scT = T.transniche_score(F["B"], F["S"]); scL = T.transniche_score(Bl, Sl)
out["rank_agreement_train_to_lockbox_mu"] = {
    "z_fixed": float(spearmanr(scT["z_fixed"], scL["mu"], nan_policy="omit")[0]),
    "pred_prob": float(spearmanr(scT["pred_prob"], scL["mu"], nan_policy="omit")[0]),
    "single_tumour_z_median": float(np.median([spearmanr(F["B"][:, k] / F["S"][:, k], scL["mu"], nan_policy="omit")[0]
                                               for k in range(F["B"].shape[1])]))}
# specificity of top lists
out["top50_frac_nonmalignant_higher"] = {m: float((ps[r] < 1).mean()) for m, r in F["rank"].items() if m != "M0"}
out["universe_frac_nonmalignant_higher_genes"] = float((ps[::5] < 1).mean())
# restricted to malignant-specific genes
for thr in (1.0, 2.0):
    ok = ps >= thr
    res = {"n_pairs": int(ok.sum()), "chance": float(np.median(rep[ok].mean(0)))}
    rr = {}
    for col, tb in (("z_fixed", None), ("pred_prob", "mu"), ("z_pooled", None), ("m4_prob", None)):
        sc = np.where(ok, t[col].values, -np.inf)
        r = T.top_n(sc, 50, tiebreak=None if tb is None else np.where(ok, t[tb].values, -np.inf))
        rr[col] = rep[r].mean(0)
        res[col] = {"median_replication": float(np.median(rr[col])), "median_sign": float(np.median(sign[r].mean(0))),
                    "top10": list(t.gene.values[r][:10] + "|" + t.axis.values[r][:10])}
    res["p_pred_vs_zfixed"] = float(wilcoxon(rr["pred_prob"], rr["z_fixed"]).pvalue)
    res["p_m4_vs_zfixed"] = float(wilcoxon(rr["m4_prob"], rr["z_fixed"]).pvalue)
    out[f"malignant_specific_ge_{thr}"] = res
# expression-stratified, strong training effects
d = pd.DataFrame({"z": t.z_fixed, "spec": np.where(ps >= 1, "malignant_specific", "nonmalignant_higher"),
                  "expr": pd.qcut(pm, 3, labels=["low", "mid", "high"]), "rep": rep.mean(1), "sign": sign.mean(1)})
s = d[d.z > 3].groupby(["expr", "spec"], observed=True).agg(n=("rep", "size"), replication=("rep", "mean"),
                                                             sign_concordance=("sign", "mean")).reset_index()
s.to_csv(os.path.join(a.out, "posthoc_strong_effects_by_specificity.csv"), index=False)
out["strong_train_effects_z_gt_3"] = {"n": int((d.z > 3).sum()), "n_malignant_specific": int(((d.z > 3) & (d.spec == "malignant_specific")).sum())}
json.dump(out, open(os.path.join(a.out, "posthoc.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
