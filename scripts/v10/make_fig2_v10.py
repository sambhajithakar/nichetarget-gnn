"""Fig. 2 (v10: panel c title and panel b label position; v9 data correction 11 Dec 2026). Stage 1: cross-patient reproducibility on 17 donors, tie-aware overlap.

Fix: v7/v8 panel c read results/replication_sensitivity/summary, whose "DE" column under the malignant-specific
rule was the masked read-out vector (artefact, median 11/25). Panels a and c now read the tie-aware audit tables
(results/revision/tie_audit/), and panel c uses the unmasked DE baseline (column "DE-unmasked", median 4/25),
which equals results/revision/sensitivity_unmasked_de.

    python3 make_fig2_v9.py --repo /path/nichetarget-gnn --out Fig2
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ORDER = [("GNN", "NicheTarget-GNN", "#0072B2"), ("LR-niche", "LR-comm. (niche)", "#E69F00"),
         ("DE-niche", "DE (niche)", "#009E73"), ("DE", "DE", "#999999")]
EXCL = ["B1_2", "B1_3"]


def strip(ax, tab, de_col, title):
    rng = np.random.default_rng(0)
    for i, (m, lab, col) in enumerate(ORDER):
        v = tab[tab.method == (de_col if m == "DE" else m)].overlap_tie_aware.to_numpy()
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=12, color=col, alpha=0.8, lw=0)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=1.2)
    ax.axhline(tab.expected_chance.median(), color="k", ls=":", lw=0.8)
    ax.set_xticks(range(len(ORDER)), [o[1] for o in ORDER], rotation=40, ha="right")
    ax.set_ylabel("Top-25 genes shared with Rep1")
    ax.set_ylim(-0.5, 25.5)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = a.repo
    d0 = pd.read_csv(f"{r}/results/revision/tie_audit/donors17_default.csv")
    d1 = pd.read_csv(f"{r}/results/revision/tie_audit/donors17_malignant_specific.csv")
    d0, d1 = d0[~d0.section.isin(EXCL)], d1[~d1.section.isin(EXCL)]
    pur = pd.read_csv(f"{r}/results/replication/summary/readout_purity.csv")
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(6.85, 3.3))
    strip(ax[0], d0, "DE", "a  Across 17 donors")
    m = pur.merge(d0[d0.method == "GNN"][["section", "overlap_tie_aware"]], on="section")
    ax[1].scatter(m.readout_purity, m.overlap_tie_aware, s=16, color="#0072B2", lw=0)
    rho, pv = spearmanr(m.readout_purity, m.overlap_tie_aware)
    ax[1].text(0.03, 0.97, f"Spearman {rho:.2f}, p = {pv:.3f}", transform=ax[1].transAxes, va="top", ha="left")
    ax[1].set_ylim(-0.5, 9.9); ax[1].set_xlabel("Read-out purity"); ax[1].set_ylabel("GNN top-25 genes shared with Rep1")
    ax[1].set_title("b  Read-out purity", loc="left", fontsize=9, fontweight="bold")
    strip(ax[2], d1, "DE-unmasked", "c  Contamination-aware")
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=600); fig.savefig(f"{a.out}.pdf")
    from PIL import Image
    Image.open(f"{a.out}.png").convert("RGB").save(f"{a.out}.tif", dpi=(600, 600), compression="tiff_lzw")  # Springer: RGB TIFF
    out = {"a": d0.groupby("method").overlap_tie_aware.median().to_dict(),
           "c": d1.groupby("method").overlap_tie_aware.median().to_dict(), "b_rho": rho, "b_p": pv, "n_b": len(m),
           "n_sections_a": d0.section.nunique(), "chance_a": d0.expected_chance.median(), "chance_c": d1.expected_chance.median()}
    print(out)


if __name__ == "__main__":
    main()
