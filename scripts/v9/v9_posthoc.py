"""Post hoc / exploratory analyses for the FIG v9 revision (11 Dec 2026). Uses only existing per-section outputs
of the public repository (no retraining). Run from the repo root:
  python v9_posthoc.py --repo /path/to/nichetarget-gnn --out outdir
"""
import argparse, os, json, itertools
import numpy as np, pandas as pd
from scipy import stats

K = 25
M = {"GNN": "NicheTarget-GNN (single model)", "LR-niche": "LR-communication (niche-stratified)",
     "DE-niche": "DE (niche-stratified)", "DE": "DE", "NbrCorr-niche": "NeighbourhoodCorr (niche-stratified)"}
rng = np.random.default_rng(0)

def load(d):
    g = pd.read_csv(os.path.join(d, "gene_scores.csv")).set_index("gene")
    return g

def ta_overlap(a, b, draws=300):
    """tie-aware expected overlap of two score vectors over the same genes"""
    a = np.nan_to_num(a, neginf=-1e9); b = np.nan_to_num(b, neginf=-1e9)
    tot = 0.0
    for _ in range(draws):
        ta = set(np.lexsort((rng.random(len(a)), -a))[:K]); tb = set(np.lexsort((rng.random(len(b)), -b))[:K])
        tot += len(ta & tb)
    return tot / draws

def boot_ci(x, f=np.median, B=5000):
    x = np.asarray(x, float); bs = [f(rng.choice(x, len(x))) for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def pair(d0, d, col, universe=None, exclude=None):
    common = set(d0.index[~d0.is_readout]) & set(d.index[~d.is_readout]) if universe is None else set(universe)
    if exclude: common -= set(exclude)
    common = sorted(common)
    return ta_overlap(d0.loc[common, col].to_numpy(float), d.loc[common, col].to_numpy(float)), len(common)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); R = a.repo; os.makedirs(a.out, exist_ok=True); rep = {}
    # ---------- Stage 1 sections (pre-specified default rule); one section per donor (B1_1)
    s1 = os.path.join(R, "results/replication")
    donors = sorted([x for x in os.listdir(s1) if os.path.isdir(os.path.join(s1, x)) and x not in ("summary", "B1_2", "B1_3", "B16")])
    D = {x: load(os.path.join(s1, x)) for x in donors}
    D = {("J2" if k == "sample2" else k): v for k, v in D.items()}
    rep1 = load(os.path.join(R, "results/xenium_rep1"))
    names = sorted(D)
    # 1. tie-aware overlap with Rep1 + bootstrap CI of the median (stage 1)
    rows = []
    for n in names:
        for s, col in M.items():
            ov, nu = pair(rep1, D[n], col); rows.append({"donor": n, "method": s, "overlap": ov, "n_universe": nu, "chance": K*K/nu})
    t1 = pd.DataFrame(rows); t1.to_csv(os.path.join(a.out, "stage1_tieaware_vs_rep1.csv"), index=False)
    s = t1.groupby("method").agg(median=("overlap", "median"), chance=("chance", "median")).round(2)
    s["ci95"] = [boot_ci(t1[t1.method == m].overlap) for m in s.index]
    rep["stage1_tieaware_vs_rep1"] = s.astype(str).to_dict()
    # 2. C: all-pair donor concordance (each donor as discovery)
    rows = []
    for x, y in itertools.combinations(names, 2):
        for sname, col in M.items():
            ov, nu = pair(D[x], D[y], col); rows.append({"a": x, "b": y, "method": sname, "overlap": ov, "chance": K*K/nu})
    ap_ = pd.DataFrame(rows); ap_.to_csv(os.path.join(a.out, "C_allpairs_stage1.csv"), index=False)
    allp = {}
    for sname in M:
        q = ap_[ap_.method == sname]
        per = {n: q[(q.a == n) | (q.b == n)].overlap.median() for n in names}
        allp[sname] = {"median_all_pairs": round(q.overlap.median(), 2), "IQR": [round(q.overlap.quantile(.25), 2), round(q.overlap.quantile(.75), 2)],
                       "median_chance": round(q.chance.median(), 2), "pairs_above_chance": int((q.overlap > q.chance).sum()), "n_pairs": len(q),
                       "per_discovery_median_range": [round(min(per.values()), 2), round(max(per.values()), 2)]}
    rep["C_allpairs_stage1"] = allp
    # 3. D: common candidate set across all donors + Rep1, excluding the union of all read-out genes
    allsets = [set(rep1.index)] + [set(v.index) for v in D.values()]
    common = set.intersection(*allsets)
    ro_union = set(rep1.index[rep1.is_readout]).union(*[set(v.index[v.is_readout]) for v in D.values()])
    U = sorted(common - ro_union)
    rows = []
    for n in names:
        for sname, col in M.items():
            ov, nu = pair(rep1, D[n], col, universe=U); rows.append({"donor": n, "method": sname, "overlap": ov, "n_universe": nu})
    dd = pd.DataFrame(rows); dd.to_csv(os.path.join(a.out, "D_common_universe_stage1.csv"), index=False)
    rep["D_common_universe"] = {"n_universe": len(U), "n_readout_union_removed": len(ro_union & common), "chance": round(K*K/len(U), 2),
                                "median_overlap": dd.groupby("method").overlap.median().round(2).to_dict(),
                                "ci95": {m: [round(v, 2) for v in boot_ci(dd[dd.method == m].overlap)] for m in M}}
    # 4. G: does GNN disagreement track read-out (state-definition) disagreement?
    rows = []
    ro1 = set(rep1.index[rep1.is_readout])
    for n in names:
        ron = set(D[n].index[D[n].is_readout]); j = len(ro1 & ron) / len(ro1 | ron)
        rows.append({"donor": n, "readout_shared_with_rep1": len(ro1 & ron), "readout_jaccard": j,
                     **{f"ov_{m}": t1[(t1.donor == n) & (t1.method == m)].overlap.item() for m in M}})
    g = pd.DataFrame(rows); g.to_csv(os.path.join(a.out, "G_readout_vs_overlap.csv"), index=False)
    rg = {m: [round(v, 3) for v in stats.spearmanr(g.readout_shared_with_rep1, g[f"ov_{m}"])] for m in M}
    rep["G_readout_vs_overlap"] = {"readout_genes_shared_with_rep1_median": float(g.readout_shared_with_rep1.median()),
                                   "range": [int(g.readout_shared_with_rep1.min()), int(g.readout_shared_with_rep1.max())],
                                   "spearman_rho_p_by_method": rg}
    # within-tumour reference points
    rep2 = load(os.path.join(R, "results/xenium_rep2"))
    rep["within_tumour_rep1_vs_rep2_tieaware"] = {m: round(pair(rep1, rep2, c)[0], 2) for m, c in M.items()}
    # GNN instability relative to the non-learned DE baseline: paired difference to DE per donor (stage 1)
    w = t1.pivot(index="donor", columns="method", values="overlap")
    rep["G_gnn_minus_DE_stage1"] = {"median_diff": float((w.GNN - w.DE).median()), "ci95": [round(v, 2) for v in boot_ci(w.GNN - w.DE)],
                                    "wilcoxon_two_sided_p": float(stats.wilcoxon(w.GNN, w.DE).pvalue)}
    # ---------- Stage 2: CIs and exact tests from tie-audit tables
    ta = os.path.join(R, "results/revision/tie_audit")
    ms = pd.read_csv(os.path.join(ta, "external_malignant_specific.csv")); de = pd.read_csv(os.path.join(ta, "external_de.csv"))
    st2 = {}
    for m in ms.method.unique():
        x = ms[ms.method == m].set_index("section").overlap_tie_aware; y = de[de.method == m].set_index("section").overlap_tie_aware
        ch = ms[ms.method == m].set_index("section").expected_chance
        diff = (x - y.reindex(x.index)).dropna()
        st2[m] = {"ms_median": round(float(x.median()), 3), "ms_ci95": [round(v, 2) for v in boot_ci(x)],
                  "default_median": round(float(y.median()), 3), "above_chance_ms": int((x > ch).sum()),
                  "sign_p_ms": float(stats.binomtest(int((x > ch).sum()), len(x), 0.5, alternative="greater").pvalue),
                  "paired_diff_median": round(float(diff.median()), 3), "paired_diff_ci95": [round(v, 2) for v in boot_ci(diff)],
                  "n_nonzero_diff": int((diff != 0).sum()),
                  "wilcoxon_one_sided_p": float(stats.wilcoxon(x.reindex(diff.index), y.reindex(diff.index), alternative="greater", zero_method="wilcox").pvalue)}
    rep["stage2"] = st2
    rep["sign_test_5_of_6_one_sided"] = float(stats.binomtest(5, 6, 0.5, alternative="greater").pvalue)
    rep["sign_test_3_of_6_one_sided"] = float(stats.binomtest(3, 6, 0.5, alternative="greater").pvalue)
    json.dump(rep, open(os.path.join(a.out, "v9_posthoc_results.json"), "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))

if __name__ == "__main__":
    main()
