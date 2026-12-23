"""Command line interface for the TransNiche workflow.

Three steps, each writing plain files you can inspect:

    transniche effects  --data DIR --out EFFECTS      # one .npz per tumour
    transniche rank     --effects EFFECTS --out RANK  # rankings built across those tumours
    transniche evaluate --rank RANK --effects HELD_OUT --out EVAL

`effects` reads 10x Xenium output: for each tumour a `*cell_feature_matrix.h5` and the matching
`*cells.parquet.gz` in the same directory. Everything is deterministic given the inputs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

from . import transniche as T

ZC = float(norm.isf(0.05))


# --------------------------------------------------------------------------- effects
def cmd_effects(a):
    os.makedirs(a.out, exist_ok=True)
    h5s = sorted(glob.glob(os.path.join(a.data, "*cell_feature_matrix.h5")))
    if not h5s:
        raise SystemExit(f"no *cell_feature_matrix.h5 found in {a.data}")
    for h5 in h5s:
        name = os.path.basename(h5).split("_")[0]
        dst = os.path.join(a.out, name + ".npz")
        if os.path.exists(dst) and not a.force:
            print(f"{name}: already done")
            continue
        cells = h5.replace("cell_feature_matrix.h5", "cells.parquet.gz")
        if not os.path.exists(cells):
            raise SystemExit(f"missing {cells}")
        t0 = time.time()
        out, info = T.tumour_effects(h5, cells, no_spill=a.no_spill)
        info["gsm"] = name
        info["seconds"] = round(time.time() - t0, 1)
        np.savez_compressed(dst, **{k: v for k, v in out.items() if k != "n_tiles"}, n_tiles=out["n_tiles"])
        json.dump(info, open(dst.replace(".npz", ".json"), "w"), indent=1)
        print(f"{name}: {info['n_malignant']} malignant cells, {info['seconds']} s")


# --------------------------------------------------------------------------- shared
def load_effects(d, min_malignant=200):
    E, names, qc = [], [], {}
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        info = json.load(open(p.replace(".npz", ".json")))
        ok = info.get("n_malignant", 0) >= min_malignant
        qc[info["gsm"]] = ok
        if ok:
            E.append(dict(np.load(p, allow_pickle=True)))
            names.append(info["gsm"])
    if not E:
        raise SystemExit(f"no tumour in {d} passed the quality gate")
    return E, names, qc


def universe(E, min_det=0.10):
    det = {}
    for e in E:
        for g, v in zip(e["genes"], e["det_mal"]):
            det.setdefault(g, []).append(v >= min_det)
    return np.array(sorted(g for g, v in det.items() if len(v) == len(E) and sum(v) >= len(E) / 2))


def stack(E, U):
    B = np.full((len(U) * len(T.AXES), len(E)), np.nan)
    S = B.copy()
    for j, e in enumerate(E):
        pos = {g: k for k, g in enumerate(e["genes"])}
        b = np.full((len(U), len(T.AXES)), np.nan)
        s = b.copy()
        for k, g in enumerate(U):
            if g in pos:
                b[k], s[k] = e["beta"][pos[g]], e["se"][pos[g]]
        B[:, j], S[:, j] = b.reshape(-1), s.reshape(-1)
    return B, S


def replication(B, S):
    with np.errstate(invalid="ignore"):
        R = (B > 0) & (norm.sf(B / S) < 0.05)
    return np.where(np.isfinite(B), R, False)


def rankings(B, S, n_top=50):
    """M1 pooled-ish z, M2 fixed-effect z, M3 predictive probability, M5 expected replication."""
    sc = T.transniche_score(B, S)
    ok = np.isfinite(B) & np.isfinite(S) & (S > 0)
    k = ok.sum(1)
    sbar = np.exp(np.where(ok, np.log(np.where(ok, S, 1.0)), 0.0).sum(1) / np.maximum(k, 1))
    m5 = norm.cdf((sc["mu"] - ZC * sbar) / np.sqrt(sc["tau2"] + sbar ** 2))
    scores = {"M2": sc["z_fixed"], "M3": sc["pred_prob"], "M5": m5}
    return scores, {m: T.top_n(v, n_top) for m, v in scores.items()}


# --------------------------------------------------------------------------- rank
def cmd_rank(a):
    os.makedirs(a.out, exist_ok=True)
    E, names, qc = load_effects(a.effects)
    U = universe(E)
    B, S = stack(E, U)
    scores, tops = rankings(B, S, a.n_top)
    pairs = [(g, ax) for g in U for ax in T.AXES]
    tab = pd.DataFrame({"gene": [p[0] for p in pairs], "axis": [p[1] for p in pairs], **scores})
    tab.to_csv(os.path.join(a.out, "pair_scores.csv.gz"), index=False)
    np.savez_compressed(os.path.join(a.out, "ranking.npz"), U=U, B=B, S=S,
                        **{"top_" + m: v for m, v in tops.items()})
    json.dump({"tumours": names, "qc": qc, "n_genes": int(len(U)), "n_pairs": int(len(pairs)),
               "n_top": a.n_top,
               "top": {m: [f"{pairs[i][0]}|{pairs[i][1]}" for i in v] for m, v in tops.items()}},
              open(os.path.join(a.out, "ranking.json"), "w"), indent=1)
    print(f"{len(names)} tumours, {len(U)} genes, {len(pairs)} pairs -> {a.out}")
    for m, v in tops.items():
        print(f"  {m}: " + ", ".join(f"{pairs[i][0]}:{pairs[i][1]}" for i in v[:5]) + " ...")


# --------------------------------------------------------------------------- evaluate
def cmd_evaluate(a):
    os.makedirs(a.out, exist_ok=True)
    R = np.load(os.path.join(a.rank, "ranking.npz"), allow_pickle=True)
    U = R["U"]
    E, names, qc = load_effects(a.effects)
    B, S = stack(E, U)
    REP = replication(B, S)
    methods = [k[4:] for k in R.files if k.startswith("top_")]
    rows = []
    for j, nm in enumerate(names):
        row = {"tumour": nm, "chance": float(REP[:, j].mean())}
        for m in methods:
            row[m] = float(REP[R["top_" + m], j].mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "replication_rate.csv"), index=False)
    res = {"n_tumours": len(names), "qc": qc,
           "median_rate": {c: float(df[c].median()) for c in df.columns if c != "tumour"}}
    if len(df) >= 5:
        res["tests"] = {}
        for m in methods:
            if m == a.reference:
                continue
            d = df[m] - df[a.reference]
            res["tests"][f"{m}_vs_{a.reference}"] = {
                "median_diff": float(d.median()), "n_better": int((d > 0).sum()),
                "p": float(wilcoxon(df[m], df[a.reference], alternative="greater").pvalue)
                if (d != 0).any() else 1.0}
    json.dump(res, open(os.path.join(a.out, "endpoints.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="transniche", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("effects", help="per-tumour niche effects from Xenium output")
    e.add_argument("--data", required=True, help="directory with *cell_feature_matrix.h5 and *cells.parquet.gz")
    e.add_argument("--out", required=True)
    e.add_argument("--no-spill", action="store_true", help="ablation: drop the spillover covariate")
    e.add_argument("--force", action="store_true")
    e.set_defaults(fn=cmd_effects)

    r = sub.add_parser("rank", help="build cross-patient rankings from a set of tumours")
    r.add_argument("--effects", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n-top", type=int, default=50)
    r.set_defaults(fn=cmd_rank)

    v = sub.add_parser("evaluate", help="replication of a ranking in held-out tumours")
    v.add_argument("--rank", required=True)
    v.add_argument("--effects", required=True, help="effects directory of the held-out tumours")
    v.add_argument("--out", required=True)
    v.add_argument("--reference", default="M2")
    v.set_defaults(fn=cmd_evaluate)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
