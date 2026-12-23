"""Stage 3f (PRESPECIFIED_STAGE3F.md): induction of the myeloid and fibroblast niche sets
by TNF-alpha and TGF-beta1 in tumour cells cultured alone.

    python scripts/transniche/stage3f.py DL_DIR OUT_DIR
"""
import gzip, json, os, sys, tarfile, io
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, binomtest

DL, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(os.path.dirname(__file__), "..", "..", "results", "transniche")
os.makedirs(OUT, exist_ok=True)

top = json.load(open(f"{R}/train/train_summary.json"))["top50"]
sets = {}
for m in ("M2", "M3", "M4"):
    for p in top[m]:
        g, a = p.split("|")
        sets.setdefault(a, set()).add(g)
univ = sorted(set(pd.read_csv(f"{R}/train/train_pair_scores.csv.gz").gene))
ens = dict(l.split("\t") for l in open(f"{R}/eval/universe_ensg.tsv").read().splitlines())
ens = {k: v.strip() for k, v in ens.items()}
e2s = {v: k for k, v in ens.items()}
ISG = {"GBP1", "STAT1", "IRF1", "TAP1"}


def qnorm(X):
    rm = X.stack().groupby(X.rank(method="first").stack().astype(int)).mean()
    return X.rank(method="first").astype(int).apply(lambda c: c.map(rm))


def setstat(v, S):
    v = v.dropna()
    inn = [g for g in v.index if g in S]
    bg = [g for g in v.index if g not in S]
    if len(inn) < 3:
        return {"n_set": len(inn), "skipped": True}
    return {"n_set": len(inn), "n_bg": len(bg), "med_set": float(v[inn].median()),
            "med_bg": float(v[bg].median()), "p": float(mannwhitneyu(v[inn], v[bg], alternative="greater").pvalue)}


def per_unit(M, S):
    n = tot = 0
    for c in M.columns:
        v = M[c].dropna()
        inn = [g for g in v.index if g in S]
        if len(inn) < 3:
            continue
        tot += 1
        n += int(v[inn].median() > v[[g for g in v.index if g not in S]].median())
    return {"n_units": tot, "n_set_higher": n, "p_sign": float(binomtest(n, tot, 0.5).pvalue) if tot else 1.0}


res = {"set_sizes": {a: len(s) for a, s in sets.items()}, "n_universe": len(univ)}

# ---------------- E1: GSE51221, 17 melanoma lines, TNF-alpha 72 h (Illumina array)
raw = pd.read_csv(f"{DL}/gse51221/non_norm.txt.gz", sep="\t", index_col=0, low_memory=False)
raw = raw.loc[:, [c for c in raw.columns if not c.startswith("Detection")]]
raw.columns = [c.replace(".AVG_Signal", "") for c in raw.columns]
X = qnorm(np.log2(raw.astype(float).clip(lower=1.0)))
import itertools
with gzip.open(f"{DL}/gse51221/gpl.annot.gz", "rt") as fh:
    skip = next(i for i, l in enumerate(fh) if l.startswith("ID\t"))
ann = pd.read_csv(f"{DL}/gse51221/gpl.annot.gz", sep="\t", skiprows=skip, index_col=0,
                  usecols=[0, 2], low_memory=False)
ann.columns = ["sym"]
sym = ann["sym"].reindex(X.index)
X = X[sym.notna().values]
X.index = sym.dropna().values
X = X.groupby(level=0).max()
sm = gzip.open(f"{DL}/gse51221/series_matrix.txt.gz", "rt").read().splitlines()
ttl = [x.strip('"') for x in [l for l in sm if l.startswith("!Sample_title")][0].split("\t")[1:]]
dsc = [x.strip('"') for x in [l for l in sm if l.startswith("!Sample_description")][0].split("\t")[1:]]
col = dict(zip(ttl, dsc))
lines = sorted({t[:-4] for t in ttl if t.endswith("_TNF")})
E1 = pd.DataFrame({ln: X[col[ln + "_TNF"]] - X[col[ln]] for ln in lines if ln in col and ln + "_TNF" in col})
E1 = E1.reindex([g for g in univ if g in E1.index])
res["E1"] = {"series": "GSE51221", "stimulus": "TNF-alpha", "n_lines": E1.shape[1],
             "n_genes_universe": int(E1.shape[0]),
             "axes": {a: setstat(E1.mean(1), s) for a, s in sets.items()},
             "per_line": {a: per_unit(E1, s) for a, s in sets.items()},
             "myeloid_without_shared_ISG": setstat(E1.mean(1).drop(index=[g for g in ISG if g in E1.index]),
                                                   sets["myeloid"] - ISG)}
E1.to_csv(f"{OUT}/e1_tnf_per_line_log2fc.csv")

# ---------------- E2: GSE154646, SW480/SW620 colon lines, TGF-beta1 vs DMSO (RSEM TPM)
# GSE203119 was named in the plan but turned out to quantify NONCODE lncRNAs only
# (no protein-coding genes), so it cannot be used; see DEVIATIONS.md.
tar = tarfile.open(f"{DL}/gse154646/GSE154646_RAW.tar")
sm2 = gzip.open(f"{DL}/gse154646/sm.txt.gz", "rt").read().splitlines()
t2 = [x.strip('"') for x in [l for l in sm2 if l.startswith("!Sample_title")][0].split("\t")[1:]]
g2 = [x.strip('"') for x in [l for l in sm2 if l.startswith("!Sample_geo_accession")][0].split("\t")[1:]]
mem = {m.name.split("_")[0]: m for m in tar.getmembers()}
prof, meta = {}, {}
for gsm, title in zip(g2, t2):
    f = tar.extractfile(mem[gsm])
    d = pd.read_csv(io.BytesIO(gzip.decompress(f.read())), sep="\t", index_col=0)
    d.index = [i.split(".")[0] for i in d.index]
    v = d["TPM"]
    v = v[[i in e2s for i in v.index]]
    v.index = [e2s[i] for i in v.index]
    prof[title] = np.log2(v.groupby(level=0).max() + 1.0)
    num = int(title.split("_")[0])
    cond = title.rsplit("_", 1)[-1]          # e.g. sw480-tet2+TGFB1
    construct, arm = cond.split("+")
    meta[title] = (construct, arm, "b1" if num <= 32 else "b2")
P = pd.DataFrame(prof)
E2 = {}
for title, (construct, arm, batch) in meta.items():
    if arm != "TGFB1":
        continue
    ctrl = [t for t, m in meta.items() if m == (construct, "DMSO", batch)]
    if ctrl:
        E2[f"GSE154646:{construct}:{batch}"] = P[title] - P[ctrl[0]]
E2 = pd.DataFrame(E2)
E2 = E2.reindex([g for g in univ if g in E2.index])
# one value per cell line: average over time points / batches of the same line
lineof = lambda c: c.split(":")[1].split("-")[0]
E2L = E2.T.groupby(E2.columns.map(lineof)).mean().T
res["E2"] = {"series": ["GSE154646"], "stimulus": "TGF-beta1",
             "n_conditions": int(E2.shape[1]), "n_lines": int(E2L.shape[1]),
             "conditions": list(E2.columns), "n_genes_universe": int(E2.shape[0]),
             "axes": {a: setstat(E2L.mean(1), s) for a, s in sets.items()},
             "per_condition": {a: per_unit(E2, s) for a, s in sets.items()}}
E2.to_csv(f"{OUT}/e2_tgfb_per_condition_log2fc.csv")

# ---------------- Holm over the two primary tests
ps = [res["E1"]["axes"]["myeloid"]["p"], res["E2"]["axes"]["fibroblast"]["p"]]
o = np.argsort(ps); run = 0.0; adj = [0.0, 0.0]
for r, i in enumerate(o):
    run = max(run, min(1.0, (2 - r) * ps[i])); adj[i] = run
res["primary"] = {"H4a_myeloid_TNF": {"p": ps[0], "p_holm": float(adj[0]), "supported": bool(adj[0] < 0.05)},
                  "H4b_fibroblast_TGFB": {"p": ps[1], "p_holm": float(adj[1]), "supported": bool(adj[1] < 0.05)}}
json.dump(res, open(f"{OUT}/stage3f_results.json", "w"), indent=1)
print(json.dumps(res["primary"], indent=1))
print(json.dumps({k: res[k]["axes"] for k in ("E1", "E2")}, indent=1))
