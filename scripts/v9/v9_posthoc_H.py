"""Post hoc analysis H (v9, 11 Dec 2026): does the niche-maximum step drive cross-patient instability?
Compares, for the stage-1 default rule, the GNN niche-max ranking with the GNN global-efficacy ranking (mean over all
target cells, no niche selection), both read from the saved per-gene scores. Also records how often the best niche
of each donor's GNN top-25 genes is a small niche (<500 target cells). Exploratory; no retraining."""
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v9_posthoc as P
ap = argparse.ArgumentParser(); ap.add_argument("--repo"); ap.add_argument("--out"); a = ap.parse_args()
s1 = os.path.join(a.repo, "results/replication")
donors = sorted(x for x in os.listdir(s1) if os.path.isdir(os.path.join(s1, x)) and x not in ("summary", "B1_2", "B1_3", "B16"))
D = {x: P.load(os.path.join(s1, x)) for x in donors}
rep1 = P.load(os.path.join(a.repo, "results/xenium_rep1"))
cols = {"niche-max": "NicheTarget-GNN (single model)", "global": "NicheTarget-GNN (global efficacy)"}
rows = []
for n in donors:
    for k, c in cols.items():
        ov, nu = P.pair(rep1, D[n], c); rows.append({"donor": n, "ranking": k, "overlap_vs_rep1": ov, "chance": 625 / nu})
t = pd.DataFrame(rows)
pairs = []
for x, y in itertools.combinations(donors, 2):
    for k, c in cols.items():
        ov, nu = P.pair(D[x], D[y], c); pairs.append({"a": x, "b": y, "ranking": k, "overlap": ov})
pp = pd.DataFrame(pairs)
small = []
for n in donors:
    info = json.load(open(os.path.join(s1, n, "run_info.json")))
    sizes = {int(k): v for k, v in info.get("niche_target_cells", {}).items()}
    g = D[n][~D[n].is_readout].sort_values(cols["niche-max"], ascending=False).head(25)
    bn = g.best_niche.dropna().astype(int)
    small.append({"donor": n, "frac_top25_best_niche_small": float(np.mean([sizes.get(b, 0) < 500 for b in bn])) if len(bn) else np.nan,
                  "niche_sizes": json.dumps(sizes)})
sm = pd.DataFrame(small)
w = t.pivot(index="donor", columns="ranking", values="overlap_vs_rep1")
from scipy.stats import wilcoxon
res = {"vs_rep1_median": t.groupby("ranking").overlap_vs_rep1.median().to_dict(),
       "vs_rep1_ci95": {k: P.boot_ci(t[t.ranking == k].overlap_vs_rep1) for k in cols},
       "global_minus_nichemax_median": float((w["global"] - w["niche-max"]).median()),
       "wilcoxon_two_sided_p": float(wilcoxon(w["global"], w["niche-max"]).pvalue),
       "allpairs_median": pp.groupby("ranking").overlap.median().to_dict(),
       "median_frac_top25_best_niche_small": float(sm.frac_top25_best_niche_small.median()),
       "chance_median": float(t.chance.median())}
os.makedirs(a.out, exist_ok=True)
t.to_csv(os.path.join(a.out, "H_global_vs_nichemax_vs_rep1.csv"), index=False)
pp.to_csv(os.path.join(a.out, "H_global_vs_nichemax_allpairs.csv"), index=False)
sm.to_csv(os.path.join(a.out, "H_best_niche_size.csv"), index=False)
json.dump(res, open(os.path.join(a.out, "H_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
