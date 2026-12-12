"""TransNiche: per-tumour niche effects with a spillover covariate, cross-patient random-effects ranking.

Design fixed in results/transniche/PRESPECIFIED_TRANSNICHE.md. Everything here is deterministic given the inputs.
"""
from __future__ import annotations

import gzip
import io

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import norm

LINEAGES = ["malignant", "fibroblast", "myeloid", "tnk", "bplasma", "endothelial", "perivascular"]
MARKERS = {
    "malignant": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT5", "KRT17"],
    "fibroblast": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA"],
    "myeloid": ["CD68", "CD163", "CSF1R", "LYZ", "C1QB"],
    "tnk": ["CD3E", "CD2", "CD8A", "NKG7", "GZMA"],
    "bplasma": ["MS4A1", "CD79A", "MZB1", "JCHAIN"],
    "endothelial": ["PECAM1", "VWF", "CDH5"],
    "perivascular": ["RGS5", "MYH11", "ACTA2"],
}
AXES = ["fibroblast", "myeloid", "tnk", "bplasma", "endothelial"]
K_NN = 15
TILE_UM = 200.0
MIN_COUNTS = 20


def read_h5(path, keep_genes=None):
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        shape = m["shape"][:]
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(shape))  # genes x cells
        ft = np.array([x.decode() for x in m["features/feature_type"][:]])
        nm = np.array([x.decode() for x in m["features/name"][:]])
        bc = np.array([x.decode() for x in m["barcodes"][:]])
    g = ft == "Gene Expression"
    if keep_genes is not None:
        g &= np.isin(nm, list(keep_genes))
    X = X.T.tocsr()[:, np.where(g)[0]]
    return X, nm[g], bc


def read_cells(path):
    raw = open(path, "rb").read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return pd.read_parquet(io.BytesIO(raw))


def lognorm(X):
    tot = np.asarray(X.sum(1)).ravel()
    Y = sp.diags(1e4 / tot) @ X
    Y = Y.tocsr()
    Y.data = np.log1p(Y.data)
    return Y.astype(np.float32), tot


def cluster_and_type(Y, genes, seed=0):
    from sklearn.cluster import KMeans
    # 2,000 most variable genes (variance of log-normalised expression)
    mu = np.asarray(Y.mean(0)).ravel()
    var = np.asarray(Y.multiply(Y).mean(0)).ravel() - mu ** 2
    hv = np.argsort(-var, kind="stable")[:2000]
    Z = Y[:, hv].toarray()
    sd = Z.std(0) + 1e-6          # in-place z-scoring (same result, lower memory for large sections)
    Z -= Z.mean(0)
    Z /= sd
    Z -= Z.mean(0)
    # PCA 20 via eigen-decomposition of the covariance (2000 x 2000)
    C = (Z.T @ Z) / len(Z)
    w, V = np.linalg.eigh(C.astype(np.float64))
    V = V[:, ::-1][:, :20]
    pcs = Z @ V.astype(np.float32)
    km = KMeans(n_clusters=20, n_init=5, random_state=seed).fit(pcs)
    cl = km.labels_
    # lineage = argmax of mean z-score of marker sets (z over cells, log-normalised)
    gi = {g: i for i, g in enumerate(genes)}
    lin_score = np.full((20, len(LINEAGES)), -np.inf)
    for li, l in enumerate(LINEAGES):
        idx = [gi[m] for m in MARKERS[l] if m in gi]
        if not idx:
            continue
        M = Y[:, idx].toarray()
        M = (M - M.mean(0)) / (M.std(0) + 1e-6)
        s = M.mean(1)
        for c in range(20):
            lin_score[c, li] = s[cl == c].mean()
    lin_of = lin_score.argmax(1)
    return cl, lin_of[cl], lin_of


def tumour_effects(h5, cells_path, gene_chunk=400, keep_genes=None, pooled_beta=None, no_spill=False):
    """Per-gene, per-axis niche effects in malignant cells for one tumour.

    Model per gene g (malignant cells): y_g = a + sum_k b_k f_k + d log(total) + c s_g + e,
    f_k = fraction of the 15 nearest cells in lineage k, s_g = mean y_g of the non-malignant cells among them.
    SE: cluster-robust (CR1), clusters = 200 um tiles.
    If pooled_beta (G x 7, centred design without intercept) is given, returns instead the tile-level score
    contributions for the pooled-model meat (second pass for M1).
    """
    X, genes, bc = read_h5(h5, keep_genes)
    cells = read_cells(cells_path).set_index("cell_id").loc[bc]
    keep = np.asarray(X.sum(1)).ravel() >= MIN_COUNTS
    X, cells = X[keep], cells.iloc[np.where(keep)[0]]
    Y, tot = lognorm(X)
    xy = cells[["x_centroid", "y_centroid"]].to_numpy(float)
    cl, lin, lin_of_cluster = cluster_and_type(Y, genes)
    n = len(lin)
    mal = lin == 0
    nm_idx = np.where(mal)[0]
    info = {"n_cells": int(n), "n_malignant": int(mal.sum()), "frac_nonmalignant": float(1 - mal.mean()),
            "lineage_counts": {l: int((lin == i).sum()) for i, l in enumerate(LINEAGES)},
            "lineage_of_cluster": [LINEAGES[i] for i in lin_of_cluster], "n_genes": int(len(genes))}
    tree = cKDTree(xy)
    _, nb = tree.query(xy[nm_idx], k=K_NN + 1)
    nb = nb[:, 1:]
    nl = lin[nb]
    F = np.stack([(nl == LINEAGES.index(a)).mean(1) for a in AXES], 1)
    nonmal_nb = nl != 0
    cnt = nonmal_nb.sum(1)
    rows = np.repeat(np.arange(len(nm_idx)), K_NN)[nonmal_nb.ravel()]
    cols = nb.ravel()[nonmal_nb.ravel()]
    wts = (1.0 / np.maximum(cnt, 1))[rows]
    W = sp.csr_matrix((wts, (rows, cols)), shape=(len(nm_idx), n))
    C = np.column_stack([F, np.log(tot[nm_idx])])            # 6 shared regressors
    Cc = C - C.mean(0)
    tiles = np.floor(xy[nm_idx] / TILE_UM).astype(int)
    _, tile_id = np.unique(tiles, axis=0, return_inverse=True)
    tile_id = tile_id.ravel()
    T = tile_id.max() + 1
    Mt = sp.csr_matrix((np.ones(len(tile_id)), (tile_id, np.arange(len(tile_id)))), shape=(T, len(tile_id)))
    Ym = Y[nm_idx]
    G = len(genes)
    out = {k: np.full((G, 5), np.nan) for k in ("beta", "se")}
    out.update({k: np.full(G, np.nan) for k in ("gamma", "mean_mal", "det_mal", "specificity")})
    xtx = np.zeros((G, 7, 7))
    xty = np.zeros((G, 7))
    meat_pooled = np.zeros((G, 7, 7))
    # lineage means for specificity (normalised counts scale, not log)
    Xn = (sp.diags(1e4 / tot) @ X).tocsr()
    lin_means = np.stack([np.asarray(Xn[lin == i].mean(0)).ravel() if (lin == i).any() else np.zeros(G)
                          for i in range(len(LINEAGES))])
    other = np.delete(lin_means, 0, axis=0).max(0)
    out["specificity"] = lin_means[0] / np.maximum(other, 1e-9)
    CtC = Cc.T @ Cc
    # a lineage absent from the tumour gives an all-zero axis: make it estimable (coef 0) and report NaN
    dead = np.where(np.diag(CtC) < 1e-12)[0]
    CtC[dead, dead] += 1.0
    info["absent_axes"] = [AXES[d] for d in dead if d < 5]
    for s0 in range(0, G, gene_chunk):
        sl = slice(s0, min(G, s0 + gene_chunk))
        Yc = Ym[:, sl].toarray().astype(np.float64)
        S = (W @ Y[:, sl]).toarray().astype(np.float64)
        if no_spill:  # ablation: model without the spill covariate (gamma = 0)
            S[:] = 0.0
        out["mean_mal"][sl] = Yc.mean(0)
        out["det_mal"][sl] = (Yc > 0).mean(0)
        Yc -= Yc.mean(0)
        S -= S.mean(0)
        g = Yc.shape[1]
        # per-gene 7x7 normal equations [C (6), s_g]
        A = np.zeros((g, 7, 7))
        A[:, :6, :6] = CtC
        cs = Cc.T @ S                                       # 6 x g
        A[:, :6, 6] = cs.T
        A[:, 6, :6] = cs.T
        A[:, 6, 6] = (S * S).sum(0)
        b = np.zeros((g, 7))
        b[:, :6] = (Cc.T @ Yc).T
        b[:, 6] = (S * Yc).sum(0)
        # genes with no spill signal: ridge the spill term so the system stays solvable (coefficient ~ 0)
        A[:, 6, 6] += 1e-8
        xtx[sl], xty[sl] = A, b
        if pooled_beta is not None:
            beta_full = pooled_beta[sl]
        else:
            beta_full = np.linalg.solve(A, b[..., None])[..., 0]
        E = Yc - Cc @ beta_full[:, :6].T - S * beta_full[:, 6]
        # tile scores u_t = sum_{i in t} x_i e_i  (7 x T x g)
        U = np.empty((7, T, g))
        for j in range(6):
            U[j] = Mt @ (Cc[:, j:j + 1] * E)
        U[6] = Mt @ (S * E)
        meat = np.einsum("atg,btg->gab", U, U) * (T / max(T - 1, 1))
        if pooled_beta is not None:
            meat_pooled[sl] = meat
            continue
        Ainv = np.linalg.inv(A)
        V = Ainv @ meat @ Ainv
        out["beta"][sl] = beta_full[:, :5]
        out["se"][sl] = np.sqrt(np.maximum(np.diagonal(V, axis1=1, axis2=2)[:, :5], 1e-30))
        out["gamma"][sl] = beta_full[:, 6]
        for d in dead:
            if d < 5:
                out["beta"][sl, d] = np.nan
                out["se"][sl, d] = np.nan
    if pooled_beta is not None:
        return meat_pooled
    out.update(genes=genes, xtx=xtx, xty=xty, n_tiles=T)
    return out, info


# ---------------------------------------------------------------- cross-patient statistics
def reml_tau2(y, v, iters=100):
    """Vectorised REML for random-effects meta-analysis. y, v: (pairs x studies), NaN = missing."""
    ok = np.isfinite(y) & np.isfinite(v)
    y = np.where(ok, y, 0.0)
    v = np.where(ok, v, 1.0)
    k = ok.sum(1)
    w0 = ok / v
    mu0 = (w0 * y).sum(1) / w0.sum(1)
    t2 = np.maximum(((ok * (y - mu0[:, None]) ** 2).sum(1) / np.maximum(k - 1, 1)) - (ok * v).sum(1) / k, 0)
    for _ in range(iters):
        w = ok / (v + t2[:, None])
        sw = w.sum(1)
        mu = (w * y).sum(1) / sw
        new = (((w ** 2) * ((y - mu[:, None]) ** 2 - v)).sum(1) / (w ** 2).sum(1)) + 1.0 / sw
        new = np.maximum(new, 0)
        if np.allclose(new, t2, rtol=1e-6, atol=1e-12):
            t2 = new
            break
        t2 = new
    w = ok / (v + t2[:, None])
    mu = (w * y).sum(1) / w.sum(1)
    se_mu = np.sqrt(1.0 / w.sum(1))
    wf = ok / v
    muf = (wf * y).sum(1) / wf.sum(1)
    Q = (wf * (y - muf[:, None]) ** 2).sum(1)
    I2 = np.where(Q > 0, np.maximum((Q - (k - 1)) / Q, 0), 0)
    return mu, t2, se_mu, I2, muf, np.sqrt(1.0 / wf.sum(1))


def transniche_score(beta, se):
    """beta, se: pairs x tumours. Returns dict of M2 (fixed-effect z) and M3 (predictive probability)."""
    mu, t2, se_mu, I2, muf, sef = reml_tau2(beta, se ** 2)
    s_med2 = np.nanmedian(se ** 2, axis=1)
    pred = norm.cdf(mu / np.sqrt(t2 + s_med2))
    return {"mu": mu, "tau2": t2, "I2": I2, "z_fixed": muf / sef, "pred_prob": pred, "s_med2": s_med2}


def top_n(score, n=50, tiebreak=None):
    """Indices of the n best scores; ties broken by tiebreak (descending) then at random (seed 0)."""
    rng = np.random.default_rng(0)
    r = rng.random(len(score))
    keys = [r] + ([-np.nan_to_num(tiebreak, nan=-np.inf)] if tiebreak is not None else []) + \
           [-np.nan_to_num(score, nan=-np.inf)]
    return np.lexsort(keys)[:n]
