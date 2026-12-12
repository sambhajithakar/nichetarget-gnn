"""Per-tumour niche effects for TransNiche (PRESPECIFIED_TRANSNICHE.md).

    python scripts/transniche/run_effects.py --set train --data DIR --out DIR
Lockbox tumours are refused unless results/transniche/FREEZE.md exists (code frozen before lockbox access).
"""
import argparse, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from nichetarget import transniche as T  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "results", "transniche")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["train", "lockbox", "external"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-spill", action="store_true", help="ablation: no spill covariate (S2)")
    ap.add_argument("--pattern", default="{gsm}_*cell_feature_matrix.h5")
    a = ap.parse_args()
    if a.set != "train" and not os.path.exists(os.path.join(HERE, "FREEZE.md")):
        sys.exit("refusing: code not frozen (results/transniche/FREEZE.md missing)")
    if a.set == "external":
        gsms = sorted(os.path.basename(p).split("_")[0] for p in glob.glob(os.path.join(a.data, "*cell_feature_matrix.h5")))
    else:
        rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(HERE, "split.tsv")).readlines()[1:]]
        gsms = [r[0] for r in rows if r[3] == a.set]
    os.makedirs(a.out, exist_ok=True)
    for gsm in gsms:
        dst = os.path.join(a.out, gsm + ".npz")
        if os.path.exists(dst):
            continue
        h5 = glob.glob(os.path.join(a.data, a.pattern.format(gsm=gsm)))[0]
        cells = h5.replace("cell_feature_matrix.h5", "cells.parquet.gz")
        t0 = time.time()
        out, info = T.tumour_effects(h5, cells, no_spill=a.no_spill)
        info["gsm"] = gsm
        info["seconds"] = round(time.time() - t0, 1)
        np.savez_compressed(dst, **{k: v for k, v in out.items() if k != "n_tiles"}, n_tiles=out["n_tiles"])
        json.dump(info, open(dst.replace(".npz", ".json"), "w"), indent=1)
        print(gsm, info["n_malignant"], info["seconds"], flush=True)


if __name__ == "__main__":
    main()
