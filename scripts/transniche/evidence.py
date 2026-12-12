"""S5: public-resource evidence for top-50 genes of each method (no wet lab).

DepMap CRISPR (Chronos) median over TNBC cell lines < -0.5; Open Targets breast carcinoma association > 0.1;
Open Targets tractability (small molecule or antibody). Fisher exact test vs the universe.
TNBC line list fixed before lockbox access (12 Dec 2026).
"""
import argparse, json, os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

TNBC = ["HCC1187", "HS578T", "CAL120", "HCC1937", "DU4475", "HCC38", "BT549", "HCC1143", "MDAMB436", "MDAMB157",
        "HCC1806", "HCC70", "HCC1395", "MDAMB231", "MDAMB468", "CAL51", "SUM102PT", "SUM149PT", "SUM159PT",
        "SUM1315MO2", "MFM223", "MDAMB453"]
AXES = ["fibroblast", "myeloid", "tnk", "bplasma", "endothelial"]

ap = argparse.ArgumentParser()
ap.add_argument("--fit", required=True)
ap.add_argument("--depmap", required=True)
ap.add_argument("--ot-assoc", required=True)
ap.add_argument("--ot-tract", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
F = pickle.load(open(a.fit, "rb"))
U = list(F["U"])
dm = pd.read_csv(a.depmap, usecols=lambda c: c in ["stripped_cell_line_name"] + U)
dm = dm[dm.stripped_cell_line_name.isin(TNBC)].set_index("stripped_cell_line_name")
med = dm.median()
ot = pd.read_csv(a.ot_assoc).groupby("symbol").score.max()
tr = pd.read_csv(a.ot_tract, sep="\t").set_index("symbol")
ev = pd.DataFrame(index=U)
ev["depmap_median_tnbc"] = med.reindex(U)
ev["depmap_dep"] = ev.depmap_median_tnbc < -0.5
ev["ot_breast"] = ot.reindex(U).fillna(0) > 0.1
ev["tractable"] = (tr.reindex(U)[["sm", "ab"]].fillna(0).sum(1) > 0)
ev["n_drugs"] = tr.reindex(U)["n_drugs"].fillna(0)
genes_of = lambda r: sorted(set(np.repeat(np.array(U), 5)[r]))  # noqa: E731
res = {"n_tnbc_lines": int(len(dm)), "universe": {c: float(ev[c].mean()) for c in ["depmap_dep", "ot_breast", "tractable"]}}
for m, r in F["rank"].items():
    if m == "M0":
        fr = {c: float(np.median([ev.loc[genes_of(rr), c].mean() for rr in r])) for c in ["depmap_dep", "ot_breast", "tractable"]}
        res[m] = {"median_fraction": fr}
        continue
    g = genes_of(r)
    d = {"n_genes": len(g)}
    for c in ["depmap_dep", "ot_breast", "tractable"]:
        x = int(ev.loc[g, c].sum())
        rest = int(ev[c].sum()) - x
        p = fisher_exact([[x, len(g) - x], [rest, len(U) - len(g) - rest]], alternative="greater")[1]
        d[c] = {"k": x, "fraction": x / len(g), "p_enrich": float(p)}
    res[m] = d
os.makedirs(a.out, exist_ok=True)
ev.to_csv(os.path.join(a.out, "universe_evidence.csv"))
json.dump(res, open(os.path.join(a.out, "evidence_S5.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
