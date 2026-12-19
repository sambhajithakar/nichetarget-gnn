"""Stage 3d (PRESPECIFIED_PARACRINE.md): induction of the replicated niche genes in PURE tumour cells.

python scripts/transniche/paracrine.py DL_DIR OUT_DIR
"""
import gzip, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, binomtest

DL, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(os.path.dirname(__file__), "..", "..", "results", "transniche")
os.makedirs(OUT, exist_ok=True)
top = json.load(open(f"{R}/train/train_summary.json"))["top50"]
univ = sorted(set(pd.read_csv(f"{R}/train/train_pair_scores.csv.gz").gene))
sets = {}
for m in ["M2", "M3", "M4"]:
    for p in top[m]:
        g, a = p.split("|"); sets.setdefault(a, set()).add(g)
TNBC = {"MDA-MB-231", "BT20", "MDAMB231", "HS578T", "MDA-MB-468", "SUM159", "BT549", "MDA-MB-453"}
spec = pd.read_csv(f"{R}/eval/universe_evidence.csv", index_col=0) if os.path.exists(f"{R}/eval/universe_evidence.csv") else None


def test(v, S):
    v = v.dropna()
    inn = [g for g in v.index if g in S]; bg = [g for g in v.index if g not in S]
    if len(inn) < 3:
        return {"n_set": len(inn), "skipped": "fewer than 3 set genes"}
    p = mannwhitneyu(v[inn], v[bg], alternative="greater").pvalue
    return {"n_set": len(inn), "n_bg": len(bg), "med_set": float(v[inn].median()),
            "med_bg": float(v[bg].median()), "p": float(p)}


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(1.0, run)
    return adj


def per_line(mat, S):
    """mat: genes x lines induction. Count lines where set median > background median."""
    n = 0; tot = 0
    for c in mat.columns:
        v = mat[c].dropna()
        inn = [g for g in v.index if g in S]
        if len(inn) < 3:
            continue
        tot += 1; n += int(v[inn].median() > v[[g for g in v.index if g not in S]].median())
    return {"n_lines": tot, "n_set_higher": n,
            "p_sign": float(binomtest(n, tot, 0.5).pvalue) if tot else 1.0}


res = {"set_sizes": {a: len(s) for a, s in sets.items()}, "n_universe": len(univ)}
IND = {}

# ---------- D1 GSE70884: breast lines + fibroblast conditioned medium (arrays)
raw = pd.read_csv(f"{DL}/GSE70884_non-normalized.txt.gz", sep="\t", index_col=0, low_memory=False)
raw = raw.loc[:, [c for c in raw.columns if not c.startswith("Detection")]].astype(float)
ann = pd.read_csv(f"{DL}/gpl.tsv", sep="\t", index_col=0)
X = np.log2(raw.clip(lower=1.0))
rank_mean = X.stack().groupby(X.rank(method="first").stack().astype(int)).mean()  # quantile normalisation
X = X.rank(method="first").stack().astype(int).map(rank_mean).unstack()
X["sym"] = ann.reindex(X.index).Symbol
X = X.dropna(subset=["sym"])
X = X.loc[X.drop(columns="sym").mean(axis=1).groupby(X.sym).idxmax()].set_index("sym")  # max-intensity probe
d1 = {}
lines = sorted({c.split("_cond_")[0] for c in X.columns})
for cm in ["cmBCAF", "cmNHDF"]:
    cols = {}
    for ln in lines:
        t = [c for c in X.columns if c.startswith(ln + "_cond_" + cm)]
        # matched control batch: ctrl2 accompanies cmNHDF where two batches exist, else the single ctrl
        cand = [c for c in X.columns if c.startswith(ln + "_cond_ctrl")]
        batches = sorted({c.split("_cond_")[1].split("_rep")[0] for c in cand})
        b = batches[0] if len(batches) == 1 else ("ctrl1" if cm == "cmBCAF" else "ctrl2")
        ctl = [c for c in cand if c.split("_cond_")[1].startswith(b + "_")]
        if t and ctl:
            cols[ln] = X[t].mean(axis=1) - X[ctl].mean(axis=1)
    d1[cm] = pd.DataFrame(cols)
IND["D1_cmBCAF"] = d1["cmBCAF"]; IND["D1_cmNHDF"] = d1["cmNHDF"]

# ---------- D2 GSE180941: IFN-gamma 0 vs 48 h, 11 cancer lines (TPM)
t = pd.read_csv(f"{DL}/GSE180941_TPM_Matrix.txt.gz", sep="\t", index_col=0)
t = t.groupby(level=0).max()
ln = sorted({c.rsplit("_", 1)[0] for c in t.columns})
IND["D2_IFNG"] = pd.DataFrame({l: np.log2((t[f"{l}_48"] + 1) / (t[f"{l}_0"] + 1)) for l in ln
                               if f"{l}_48" in t.columns and f"{l}_0" in t.columns})

# ---------- D3 GSE331483: MCF7 sorted (CD45-) after myeloid co-culture (counts)
c = pd.read_csv(f"{DL}/GSE331483_data.txt.gz", sep="\t", index_col=0)
c = c.groupby(level=0).sum()
cpm = c / c.sum() * 1e6
IND["D3_myeloid_coculture"] = pd.DataFrame(
    {h: np.log2((cpm[[x for x in cpm.columns if x.startswith("M" + h)]].mean(axis=1) + 1)
                / (cpm[[x for x in cpm.columns if x.startswith("MA")]].mean(axis=1) + 1)) for h in ["24", "72"]})

# ---------- endpoints
PRIMARY = {"D1_cmBCAF": "fibroblast", "D2_IFNG": "tnk", "D3_myeloid_coculture": "myeloid"}
for k, mat in IND.items():
    mat = mat.loc[[g for g in mat.index if g in univ]]
    IND[k] = mat
    med = mat.median(axis=1)
    e = {"n_columns": int(mat.shape[1]), "columns": list(mat.columns), "n_universe_genes": int(len(mat))}
    for a in ["fibroblast", "myeloid", "tnk"]:
        e[a] = test(med, sets[a])
        e[a]["per_line"] = per_line(mat, sets[a])
    tn = [c for c in mat.columns if c.replace("-", "").upper() in {x.replace("-", "").upper() for x in TNBC}]
    if tn:
        e["tnbc_only"] = {"columns": tn, **test(mat[tn].median(axis=1), sets[PRIMARY.get(k, "fibroblast")])}
    if spec is not None:
        ms = [g for g in mat.index if g in spec.index and spec.loc[g].get("malignant_specific", False)]
        if len(ms) > 20:
            e["malignant_specific_only"] = test(med.loc[ms], sets[PRIMARY.get(k, "fibroblast")])
    a = PRIMARY.get(k)
    if a:
        e["top_induced_set_genes"] = med[[g for g in med.index if g in sets[a]]].sort_values(ascending=False).head(5).round(3).to_dict()
    res[k] = e
ps = [res[k][PRIMARY[k]]["p"] for k in PRIMARY]
for k, h in zip(PRIMARY, holm(ps)):
    r = res[k][PRIMARY[k]]
    r["p_holm"] = float(h)
    r["supported"] = bool(h < 0.05 and r["med_set"] > r["med_bg"])
json.dump(res, open(f"{OUT}/paracrine_results.json", "w"), indent=1)
rows = []
for k, mat in IND.items():
    med = mat.median(axis=1)
    for a, S in sets.items():
        for g in sorted(S):
            if g in med.index:
                rows.append({"dataset": k, "axis": a, "gene": g, "median_induction_log2": round(float(med[g]), 4)})
pd.DataFrame(rows).to_csv(f"{OUT}/paracrine_per_gene.csv", index=False)
print(json.dumps(res, indent=1))
