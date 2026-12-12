"""Fit TransNiche and all comparators on Train-T only (PRESPECIFIED_TRANSNICHE.md).

    python scripts/transniche/fit_train.py --effects DIR --data DIR --genept PKL --out DIR
Writes rankings (top-50 pairs per method), fitted models and the universe to --out.
"""
import argparse, glob, json, os, pickle, sys
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nichetarget import transniche as T  # noqa: E402

N_TOP = 50
GBM = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
HERE = os.path.join(os.path.dirname(__file__), "..", "..", "results", "transniche")


def load_effects(paths):
    E = [dict(np.load(p, allow_pickle=True)) for p in paths]
    infos = [json.load(open(p.replace(".npz", ".json"))) for p in paths]
    return E, infos


GENE_KEYS = ("beta", "se", "gamma", "mean_mal", "det_mal", "specificity", "xtx", "xty")


def align(e, genes):
    pos = {g: k for k, g in enumerate(e["genes"])}
    idx = np.array([pos[g] for g in genes])
    out = {k: e[k][idx] for k in GENE_KEYS}
    out["genes"] = genes
    return out


def qc_ok(info):
    return info["n_malignant"] >= 1000 and info["frac_nonmalignant"] >= 0.05


def stack_pairs(E, gidx):
    """beta, se as pairs x tumours, pairs ordered gene-major (gene i, axis k) -> i*5+k."""
    B = np.stack([e["beta"][gidx].reshape(-1) for e in E], 1)
    S = np.stack([e["se"][gidx].reshape(-1) for e in E], 1)
    return B, S


def gene_stat(E, gidx, key):
    return np.stack([e[key][gidx] for e in E], 1)  # genes x tumours


def meta_features(B, S, E, gidx, gpcs):
    """Features of every pair from a set of tumours (M4)."""
    sc = T.transniche_score(B, S)
    Z = B / S
    n_g = len(gidx)
    rep = lambda v: np.repeat(v, 5)  # gene-level -> pair-level  # noqa: E731
    f = {
        "mu": sc["mu"], "tau": np.sqrt(sc["tau2"]), "I2": sc["I2"], "pred_prob": sc["pred_prob"],
        "z_q10": np.nanpercentile(Z, 10, axis=1), "z_q50": np.nanpercentile(Z, 50, axis=1),
        "z_q90": np.nanpercentile(Z, 90, axis=1), "frac_sig": (Z > 1.96).mean(1),
        "mean_mal": rep(np.nanmean(gene_stat(E, gidx, "mean_mal"), 1)),
        "det_mal": rep(np.nanmean(gene_stat(E, gidx, "det_mal"), 1)),
        "specificity": rep(np.log10(np.nanmedian(gene_stat(E, gidx, "specificity"), 1) + 1e-3)),
        "gamma": rep(np.nanmedian(gene_stat(E, gidx, "gamma"), 1)),
    }
    for k, a in enumerate(T.AXES):
        f["axis_" + a] = np.tile(np.eye(5)[k], n_g)
    df = pd.DataFrame(f)
    if gpcs is not None:
        P = np.repeat(gpcs, 5, axis=0)
        for j in range(P.shape[1]):
            df[f"genept_{j}"] = P[:, j]
    return df


def single_features(e, gidx, prior_df, gpcs):
    """H2 features: one tumour's own estimates + priors (mu, tau, I2, pred_prob) from another tumour set."""
    rep = lambda v: np.repeat(v, 5)  # noqa: E731
    b = e["beta"][gidx].reshape(-1)
    s = e["se"][gidx].reshape(-1)
    df = pd.DataFrame({
        "z_j": b / s, "beta_j": b, "se_j": s,
        "mean_mal_j": rep(e["mean_mal"][gidx]), "det_mal_j": rep(e["det_mal"][gidx]),
        "spec_j": rep(np.log10(e["specificity"][gidx] + 1e-3)), "gamma_j": rep(e["gamma"][gidx]),
        "prior_mu": prior_df["mu"].values, "prior_tau": prior_df["tau"].values,
        "prior_I2": prior_df["I2"].values, "prior_pred": prior_df["pred_prob"].values,
    })
    for k, a in enumerate(T.AXES):
        df["axis_" + a] = np.tile(np.eye(5)[k], len(gidx))
    if gpcs is not None:
        P = np.repeat(gpcs, 5, axis=0)
        for j in range(P.shape[1]):
            df[f"genept_{j}"] = P[:, j]
    return df


def replicated(e, gidx):
    b = e["beta"][gidx].reshape(-1)
    s = e["se"][gidx].reshape(-1)
    return (b > 0) & (norm.sf(b / s) < 0.05)


def genept_pcs(path, genes, n=32):
    z = np.load(path)  # npz converted from the GenePT pickle (scripts/transniche/genept_convert.py)
    emb = {k.upper(): v for k, v in zip(z["genes"], z["emb"].astype(float))}
    have = [g.upper() in emb for g in genes]
    M = np.stack([emb[g.upper()] for g, h in zip(genes, have) if h])
    pca = PCA(n_components=n, random_state=0).fit(M)
    out = np.full((len(genes), n), np.nan)
    out[np.array(have)] = pca.transform(M)
    return out, float(np.mean(have)), pca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effects", required=True)
    ap.add_argument("--data", required=True, help="raw GSE348499 files (second pass for the pooled model M1)")
    ap.add_argument("--genept", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.effects, "*.npz")))
    E, infos = load_effects(paths)
    qc = [qc_ok(i) for i in infos]
    log = {"train_tumours": [i["gsm"] for i in infos], "qc_pass": qc}
    E = [e for e, q in zip(E, qc) if q]
    infos = [i for i, q in zip(infos, qc) if q]
    # panels differ slightly between samples (5,001 vs 5,101 genes): align on the shared genes
    common = set(E[0]["genes"])
    for e in E[1:]:
        common &= set(e["genes"])
    genes = np.array([g for g in E[0]["genes"] if g in common])
    E = [align(e, genes) for e in E]
    log["n_shared_genes"] = int(len(genes))
    det = gene_stat(E, np.arange(len(genes)), "det_mal")
    gidx = np.where(((det >= 0.10).mean(1) >= 0.5))[0]
    U = genes[gidx]
    log.update(n_tumours=len(E), n_universe=len(U), n_pairs=5 * len(U))
    B, S = stack_pairs(E, gidx)
    pair_gene = np.repeat(U, 5)
    pair_axis = np.tile(T.AXES, len(U))

    # ---- M0 single-tumour rankings
    rank = {"M0": [T.top_n(B[:, t] / S[:, t], N_TOP) for t in range(len(E))]}
    # ---- M2, M3
    sc = T.transniche_score(B, S)
    rank["M2"] = T.top_n(sc["z_fixed"], N_TOP)
    rank["M3"] = T.top_n(sc["pred_prob"], N_TOP, tiebreak=sc["mu"])
    # ---- M1 pooled with tumour intercepts (centred design), cluster-robust with tiles, second pass
    XtX = sum(e["xtx"][gidx] for e in E)
    Xty = sum(e["xty"][gidx] for e in E)
    beta_p = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    meat = np.zeros_like(XtX)
    keep_genes = set(U)
    for i in infos:
        h5 = glob.glob(os.path.join(a.data, i["gsm"] + "_*cell_feature_matrix.h5"))[0]
        full = T.read_h5(h5)[1]
        pb = np.zeros((len(full), 7))
        pos = {g: k for k, g in enumerate(full)}
        for k, g in enumerate(U):
            pb[pos[g]] = beta_p[k]
        m = T.tumour_effects(h5, h5.replace("cell_feature_matrix.h5", "cells.parquet.gz"), pooled_beta=pb)
        meat += m[[pos[g] for g in U]]
    Ainv = np.linalg.inv(XtX)
    Vp = Ainv @ meat @ Ainv
    se_p = np.sqrt(np.diagonal(Vp, axis1=1, axis2=2)[:, :5])
    z_pool = (beta_p[:, :5] / se_p).reshape(-1)
    rank["M1"] = T.top_n(z_pool, N_TOP)
    # ---- GenePT PCs
    gpcs, cover, pca = genept_pcs(a.genept, U)
    log["genept_coverage"] = cover
    # ---- M4 (and M4-noLLM): leave-one-tumour-out training rows
    Xs, ys = [], []
    for h in range(len(E)):
        others = [t for t in range(len(E)) if t != h]
        df = meta_features(B[:, others], S[:, others], [E[t] for t in others], gidx, gpcs)
        Xs.append(df)
        ys.append(replicated(E[h], gidx))
    Xtr = pd.concat(Xs, ignore_index=True)
    ytr = np.concatenate(ys)
    m4 = HistGradientBoostingClassifier(**GBM).fit(Xtr, ytr)
    cols_nollm = [c for c in Xtr.columns if not c.startswith("genept_")]
    m4n = HistGradientBoostingClassifier(**GBM).fit(Xtr[cols_nollm], ytr)
    full_df = meta_features(B, S, E, gidx, gpcs)
    p4 = m4.predict_proba(full_df)[:, 1]
    p4n = m4n.predict_proba(full_df[cols_nollm])[:, 1]
    rank["M4"] = T.top_n(p4, N_TOP)
    rank["M4_noLLM"] = T.top_n(p4n, N_TOP)
    # ---- M3-nospill ablation needs effects without the spill covariate: computed by fit_nospill (separate pass)
    # ---- H2 model: tumour j features + priors from 10 other tumours (A); label = replicates in >= 50% of B (11)
    rng = np.random.default_rng(0)
    Xh, yh = [], []
    for j in range(len(E)):
        others = [t for t in range(len(E)) if t != j]
        A = sorted(rng.choice(others, size=len(others) // 2, replace=False).tolist())
        Bset = [t for t in others if t not in A]
        prior = meta_features(B[:, A], S[:, A], [E[t] for t in A], gidx, None)
        df = single_features(E[j], gidx, prior, gpcs)
        lab = np.mean([replicated(E[t], gidx) for t in Bset], 0) >= 0.5
        sel = df["z_j"].values > 1.96   # rows = tumour j's nominally significant pairs
        Xh.append(df[sel])
        yh.append(lab[sel])
    Xh = pd.concat(Xh, ignore_index=True)
    yh = np.concatenate(yh)
    h2 = HistGradientBoostingClassifier(**GBM).fit(Xh, yh)
    cols_h2n = [c for c in Xh.columns if not c.startswith("genept_")]
    h2n = HistGradientBoostingClassifier(**GBM).fit(Xh[cols_h2n], yh)
    log.update(m4_rows=int(len(ytr)), m4_pos_rate=float(ytr.mean()), h2_rows=int(len(yh)), h2_pos_rate=float(yh.mean()))

    # ---- outputs
    tab = pd.DataFrame({"gene": pair_gene, "axis": pair_axis, "mu": sc["mu"], "tau2": sc["tau2"], "I2": sc["I2"],
                        "z_fixed": sc["z_fixed"], "pred_prob": sc["pred_prob"], "z_pooled": z_pool,
                        "m4_prob": p4, "m4_noLLM_prob": p4n})
    tab.to_csv(os.path.join(a.out, "train_pair_scores.csv.gz"), index=False)
    pickle.dump({"rank": rank, "U": U, "gidx": gidx, "m4": m4, "m4n": m4n, "h2": h2, "h2n": h2n,
                 "cols_nollm": cols_nollm, "cols_h2n": cols_h2n, "gpcs": gpcs, "B": B, "S": S,
                 "train_gsm": [i["gsm"] for i in infos], "beta_pooled": beta_p, "se_pooled": se_p},
                open(os.path.join(a.out, "train_fit.pkl"), "wb"))
    tops = {m: (pair_gene[r] + "|" + pair_axis[r]).tolist() for m, r in rank.items() if m != "M0"}
    json.dump({"log": log, "top50": tops}, open(os.path.join(a.out, "train_summary.json"), "w"), indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
