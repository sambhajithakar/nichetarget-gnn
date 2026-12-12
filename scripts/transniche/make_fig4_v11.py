"""Fig. 4 (v11): Stage 3, TransNiche in 44 TNBC patients (GSE348499; 22 train / 22 lockbox) and 6 external tumours.

    python3 make_fig4_v11.py --res /path/nichetarget-gnn/results/transniche --out Fig4
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

M = [("M0", "Single\ntumour", "#999999"), ("M1", "Pooled\ncells", "#56B4E9"), ("M2", "Fixed-effect\nmeta-analysis", "#009E73"),
     ("M3", "Transfer\nprobability", "#E69F00"), ("M4", "AI ranker\n(+GenePT)", "#0072B2")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    e = f"{a.res}/eval"
    rl = pd.read_csv(f"{e}/replication_rate_lockbox.csv"); rx = pd.read_csv(f"{e}/replication_rate_external.csv")
    h2 = pd.read_csv(f"{e}/h2_auc_lockbox.csv"); ph = json.load(open(f"{e}/posthoc.json"))
    st = pd.read_csv(f"{e}/posthoc_strong_effects_by_specificity.csv")
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(6.85, 5.6))
    rng = np.random.default_rng(0)
    # a replication rate in lockbox (dots) and external (triangles)
    A = ax[0, 0]
    for i, (m, lab, col) in enumerate(M):
        v = rl[m].to_numpy() * 100
        A.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=col, alpha=0.8, lw=0)
        A.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color="k", lw=1.2)
        A.scatter(np.full(len(rx), i + 0.32), rx[m] * 100, marker="^", s=10, facecolor="none", edgecolor=col, lw=0.7)
    A.axhline(rl.chance.median() * 100, color="k", ls=":", lw=0.8)
    A.set_xticks(range(len(M)), [x[1] for x in M], fontsize=7)
    A.set_ylabel("Top-50 pairs replicated per tumour (%)"); A.set_ylim(0, 100)
    A.set_title("a  Replication in held-out tumours", loc="left", fontsize=9, fontweight="bold")
    # b H2 AUROC
    B = ax[0, 1]
    cols = [("auc_z", "Tumour's own z", "#999999"), ("auc_prior", "Cohort prior", "#E69F00"),
            ("auc_ai_noLLM", "AI, no LLM", "#56B4E9"), ("auc_ai", "AI + GenePT", "#0072B2")]
    for _, r in h2.iterrows():
        B.plot(range(4), [r[c[0]] for c in cols], color="0.8", lw=0.5, zorder=0)
    for i, (c, lab, col) in enumerate(cols):
        B.scatter(np.full(len(h2), i), h2[c], s=10, color=col, lw=0)
        B.plot([i - 0.25, i + 0.25], [h2[c].median()] * 2, color="k", lw=1.2)
    B.axhline(0.5, color="k", ls=":", lw=0.8)
    B.set_xticks(range(4), [c[1] for c in cols], fontsize=7, rotation=20, ha="right"); B.set_ylim(0.3, 1.02)
    B.set_ylabel("AUROC: which own hits hold in other patients")
    B.set_title("b  Single-tumour deployment (22 lockbox)", loc="left", fontsize=9, fontweight="bold")
    # c all genes vs malignant-specific genes
    C = ax[1, 0]
    keys = [("z_fixed", "M2", "Fixed-effect"), ("pred_prob", "M3", "Transfer prob."), ("z_pooled", "M1", "Pooled"), ("m4_prob", "M4", "AI ranker")]
    allv = [rl[m].median() * 100 for _, m, _ in keys]
    spec = [ph["malignant_specific_ge_1.0"][k]["median_replication"] * 100 for k, _, _ in keys]
    x = np.arange(len(keys))
    C.bar(x - 0.18, allv, 0.36, color="#bbbbbb", label="All genes")
    C.bar(x + 0.18, spec, 0.36, color="#D55E00", label="Malignant-specific genes only")
    C.axhline(rl.chance.median() * 100, color="k", ls=":", lw=0.8)
    C.axhline(ph["malignant_specific_ge_1.0"]["chance"] * 100, color="#D55E00", ls=":", lw=0.8)
    C.set_xticks(x, [k[2] for k in keys], fontsize=7); C.set_ylim(0, 112); C.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    C.set_ylabel("Median top-50 replication (%)")
    C.set_title("c  Post hoc: malignant-specific genes only", loc="left", fontsize=9, fontweight="bold")
    # d strong effects sign concordance by specificity and expression
    D = ax[1, 1]
    for j, (sp, col, lab) in enumerate([("nonmalignant_higher", "#bbbbbb", "Higher in neighbours"),
                                        ("malignant_specific", "#D55E00", "Malignant-specific")]):
        s = st[st.spec == sp].set_index("expr").reindex(["low", "mid", "high"])
        D.bar(np.arange(3) + (j - 0.5) * 0.36, s.sign_concordance * 100, 0.36, color=col, label=lab)
        for k, (n, v) in enumerate(zip(s.n, s.sign_concordance)):
            D.text(k + (j - 0.5) * 0.36, v * 100 + 1.5, f"n={int(n)}", ha="center", fontsize=6)
    D.axhline(50, color="k", ls=":", lw=0.8)
    D.set_xticks(range(3), ["Low", "Mid", "High"]); D.set_xlabel("Expression in malignant cells (tertile)")
    D.set_ylabel("Same sign in lockbox tumours (%)"); D.set_ylim(0, 112); D.legend(frameon=False, fontsize=7, loc="upper center", ncol=2)
    D.set_title("d  Post hoc: strong training effects (z > 3)", loc="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=600); fig.savefig(f"{a.out}.pdf")
    from PIL import Image
    Image.open(f"{a.out}.png").convert("RGB").save(f"{a.out}.tif", dpi=(600, 600), compression="tiff_lzw")


if __name__ == "__main__":
    main()
