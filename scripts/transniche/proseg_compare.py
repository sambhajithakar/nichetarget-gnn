"""Stage 3c (PRESPECIFIED_PROSEG.md): Proseg re-segmented counts through the frozen stage-3 code; compare with original.

python scripts/transniche/proseg_compare.py PROSEG_OUT_DIR ORIG_DATA_DIR ORIG_EFFECTS_DIR OUT_DIR
"""
import glob, gzip, io, json, os, sys
import h5py, numpy as np, pandas as pd, scipy.io, scipy.sparse as sp
from scipy.stats import norm, wilcoxon, spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nichetarget import transniche as T  # noqa: E402

PO, OD, OE, OUT = sys.argv[1:5]
R = os.path.join(os.path.dirname(__file__), "..", "..", "results", "transniche")
os.makedirs(OUT, exist_ok=True)
split = pd.read_csv(f"{R}/split.tsv", sep="\t")
pat2gsm = dict(zip(split.patient, split.gsm))
top = json.load(open(f"{R}/train/train_summary.json"))["top50"]
NONMAL_MARK = sorted({g for l in ["fibroblast", "myeloid", "tnk", "bplasma", "endothelial"] for g in T.MARKERS[l]})


def convert(d):
    """Proseg MatrixMarket counts + cell metadata -> Xenium-style h5 + cells parquet (in d)."""
    h5 = os.path.join(d, "proseg_cell_feature_matrix.h5")
    cp = os.path.join(d, "proseg_cells.parquet.gz")
    if os.path.exists(h5):
        return h5, cp
    X = scipy.io.mmread(gzip.open(os.path.join(d, "counts.csv.gz"))).tocsr()   # cells x genes
    genes = pd.read_csv(os.path.join(d, "genes.csv.gz"), usecols=["gene"]).gene.to_numpy()
    cells = pd.read_csv(os.path.join(d, "cells.csv.gz"))
    bc = np.array([f"c{c}" for c in cells.cell])
    Xc = X.T.tocsc()  # genes x cells
    with h5py.File(h5, "w") as f:
        m = f.create_group("matrix")
        m["data"], m["indices"], m["indptr"] = Xc.data.astype(np.float32), Xc.indices, Xc.indptr
        m["shape"] = np.array(Xc.shape)
        m["barcodes"] = np.array([b.encode() for b in bc])
        ft = m.create_group("features")
        ft["name"] = np.array([g.encode() for g in genes])
        ft["feature_type"] = np.array([b"Gene Expression"] * len(genes))
    df = pd.DataFrame({"cell_id": bc, "x_centroid": cells.centroid_x, "y_centroid": cells.centroid_y})
    buf = io.BytesIO(); df.to_parquet(buf); open(cp, "wb").write(gzip.compress(buf.getvalue()))
    return h5, cp


def contamination(h5, cp):
    """Share of malignant-cell counts from non-malignant marker genes (same filtering and typing as tumour_effects)."""
    X, genes, bc = T.read_h5(h5)
    keep = np.asarray(X.sum(1)).ravel() >= T.MIN_COUNTS
    X = X[keep]
    Y, tot = T.lognorm(X)
    _, lin, _ = T.cluster_and_type(Y, genes)
    mal = lin == 0
    idx = [i for i, g in enumerate(genes) if g in NONMAL_MARK]
    return float(X[mal][:, idx].sum() / X[mal].sum()), int(keep.sum()), int(mal.sum())


def rep_rate(npz, pairs):
    e = np.load(npz, allow_pickle=True)
    pos = {g: k for k, g in enumerate(e["genes"])}
    out = []
    for p in pairs:
        g, a = p.split("|"); j = T.AXES.index(a)
        if g not in pos or not np.isfinite(e["beta"][pos[g], j]):
            out.append(False); continue
        b, s = e["beta"][pos[g], j], e["se"][pos[g], j]
        out.append(bool(b > 0 and norm.sf(b / s) < 0.05))
    return np.array(out)


def betas(npz):
    e = np.load(npz, allow_pickle=True)
    return pd.DataFrame(e["beta"], index=e["genes"], columns=T.AXES)


rows, per_pair = [], []
for d in sorted(glob.glob(os.path.join(PO, "P*"))):
    pat = os.path.basename(d)
    if not open(os.path.join(d, "log.txt")).read().strip().splitlines()[-1].startswith("exit 0"):
        rows.append({"patient": pat, "status": "proseg failed/timeout"}); continue
    gsm = pat2gsm[pat]
    h5, cp = convert(d)
    dst = os.path.join(OUT, gsm + "_proseg.npz")
    if not os.path.exists(dst):
        out, info = T.tumour_effects(h5, cp)
        np.savez_compressed(dst, **{k: v for k, v in out.items() if k != "n_tiles"}, n_tiles=out["n_tiles"])
        json.dump(info, open(dst.replace(".npz", ".json"), "w"), indent=1)
    info_p = json.load(open(dst.replace(".npz", ".json")))
    info_o = json.load(open(os.path.join(OE, gsm + ".json")))
    oh5 = glob.glob(os.path.join(OD, gsm + "_*cell_feature_matrix.h5"))[0]
    ci_o = contamination(oh5, oh5.replace("cell_feature_matrix.h5", "cells.parquet.gz"))
    ci_p = contamination(h5, cp)
    row = {"patient": pat, "gsm": gsm, "status": "ok", "proseg_seconds": int(open(os.path.join(d, "log.txt")).read().split("secs")[-1]),
           "cells_orig": ci_o[1], "cells_proseg": ci_p[1], "malignant_orig": ci_o[2], "malignant_proseg": ci_p[2],
           "contam_orig": ci_o[0], "contam_proseg": ci_p[0]}
    bo, bp = betas(os.path.join(OE, gsm + ".npz")), betas(dst)
    for m in ["M2", "M3", "M4"]:
        ro, rp = rep_rate(os.path.join(OE, gsm + ".npz"), top[m]), rep_rate(dst, top[m])
        row[f"rep_{m}_orig"], row[f"rep_{m}_proseg"] = ro.mean(), rp.mean()
    tb = [(p.split("|")[0], p.split("|")[1]) for p in top["M2"]]
    x = [bo.loc[g, a] if g in bo.index else np.nan for g, a in tb]; y = [bp.loc[g, a] if g in bp.index else np.nan for g, a in tb]
    ok = np.isfinite(x) & np.isfinite(y)
    row["rho_top50_M2"] = float(spearmanr(np.array(x)[ok], np.array(y)[ok])[0])
    row["median_beta_ratio_top50_M2"] = float(np.median(np.array(y)[ok]) / np.median(np.array(x)[ok]))
    common = bo.index.intersection(bp.index)
    A, B = bo.loc[common].to_numpy().ravel(), bp.loc[common].to_numpy().ravel(); ok = np.isfinite(A) & np.isfinite(B)
    row["rho_all_pairs"] = float(spearmanr(A[ok], B[ok])[0])
    e = np.load(dst, allow_pickle=True); spec = dict(zip(e["genes"], e["specificity"]))
    g50 = sorted({p.split("|")[0] for m in ["M2", "M3", "M4"] for p in top[m]})
    row["top_genes_nonmal_higher_proseg"] = float(np.mean([spec[g] < 1 for g in g50 if g in spec]))
    rows.append(row)
    for (g, a), xo, yp in zip(tb, x, y):
        per_pair.append({"patient": pat, "pair": f"{g}|{a}", "beta_orig": xo, "beta_proseg": yp})
    print(pat, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "proseg_per_tumour.csv"), index=False)
pd.DataFrame(per_pair).to_csv(os.path.join(OUT, "proseg_top50_M2_betas.csv"), index=False)
ok = df[df.status == "ok"]
res = {"n_tumours_ok": int(len(ok)), "missing": df[df.status != "ok"].patient.tolist()}
if len(ok) >= 2:
    d = ok.rep_M2_orig - ok.rep_M2_proseg
    p1 = wilcoxon(ok.rep_M2_orig, ok.rep_M2_proseg, alternative="greater").pvalue if (d != 0).any() else 1.0
    res["P1"] = {"median_orig": float(ok.rep_M2_orig.median()), "median_proseg": float(ok.rep_M2_proseg.median()),
                 "median_drop_points": float(100 * d.median()), "n_drop": int((d > 0).sum()), "n_rise": int((d < 0).sum()),
                 "p_one_sided": float(p1)}
    res["P1"]["verdict"] = ("spillover contributes materially" if (p1 < 0.05 and 100 * d.median() >= 10)
                            else "largely robust to re-segmentation" if 100 * d.median() < 10 else "drop >= 10 points but not significant")
    dc = ok.contam_proseg - ok.contam_orig
    res["P2"] = {"median_orig": float(ok.contam_orig.median()), "median_proseg": float(ok.contam_proseg.median()),
                 "median_change": float(dc.median()), "n_lower": int((dc < 0).sum()),
                 "p_two_sided": float(wilcoxon(ok.contam_orig, ok.contam_proseg).pvalue)}
    res["P2"]["positive_control_holds"] = bool(dc.median() < 0)
    for m in ["M3", "M4"]:
        res[f"secondary_{m}"] = {"median_orig": float(ok[f"rep_{m}_orig"].median()), "median_proseg": float(ok[f"rep_{m}_proseg"].median()),
                                 "p_one_sided": float(wilcoxon(ok[f"rep_{m}_orig"], ok[f"rep_{m}_proseg"], alternative="greater").pvalue)}
    for k in ["rho_top50_M2", "rho_all_pairs", "median_beta_ratio_top50_M2", "top_genes_nonmal_higher_proseg"]:
        res[f"median_{k}"] = float(ok[k].median())
json.dump(res, open(os.path.join(OUT, "proseg_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
