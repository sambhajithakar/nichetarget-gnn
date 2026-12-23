# Stage 3f results: the myeloid-niche genes are TNF-alpha-inducible in tumour cells alone; the fibroblast set is not TGF-beta-inducible

Plan: `PRESPECIFIED_STAGE3F.md`, pushed before the expression data were opened. Run 2026-12-23.
Script: `scripts/transniche/stage3f.py`.

## Primary tests

* **H4a, myeloid axis, TNF-alpha (GSE51221, 17 melanoma cell lines, 72 h, no immune cells):
  SUPPORTED.** The 41 replicated myeloid-niche genes rose more than the rest of the 991-gene
  universe (median log2 fold change +0.079 against
  -0.011, one-sided Mann-Whitney p = 1.9e-07,
  Holm-adjusted 3.8e-07), and the set median exceeded the
  background median in 16 of
  17 cell lines (sign test p = 2.7e-04).
  Removing the four interferon-stimulated genes shared with the T/NK set (GBP1, STAT1, IRF1, TAP1)
  leaves the result intact (37 genes, p = 1.0e-05), so it is not
  carried by the interferon programme alone.
* **H4b, fibroblast axis, TGF-beta1 (GSE154646, SW480 and SW620 colon cancer lines, two constructs,
  two batches, no fibroblasts): NOT SUPPORTED.** The 11 fibroblast-niche genes did not rise
  (median -0.129 against -0.017,
  p = 0.72), and the set median was higher in only
  3 of 8
  conditions. With two cell lines from one tissue this test is underpowered, and TGF-beta is only one
  of the mediators a fibroblast neighbourhood supplies, so the fibroblast axis stays open.

## All five axis sets under each stimulus

| axis set | n genes | TNF median | TNF background | TNF p | TNF lines higher | TGF-beta median | background | p | conditions higher |
|---|---|---|---|---|---|---|---|---|---|
| myeloid | 41 | +0.079 | -0.011 | 1.9e-07 | 16/17 | +0.039 | -0.021 | 0.06 | 7/8 |
| tnk | 16 | +0.274 | -0.010 | 1.1e-08 | 17/17 | +0.133 | -0.020 | 0.045 | 5/8 |
| fibroblast | 11 | -0.042 | -0.009 | 0.7 | 11/17 | -0.129 | -0.017 | 0.72 | 3/8 |
| bplasma | 3 | +0.004 | -0.009 | 0.46 | 10/17 | -0.172 | -0.017 | 0.87 | 2/8 |
| endothelial | 6 | -0.017 | -0.009 | 0.51 | 11/17 | -0.220 | -0.016 | 0.97 | 0/8 |

TNF-alpha raises its own set and the T/NK set (which it is known to induce through NF-kB and the
interferon programme) and leaves the fibroblast, B/plasma and endothelial sets unchanged. Under
TGF-beta no axis set rose; the endothelial set fell in all eight conditions.

## What this adds

Stage 3d could support only the T/NK axis. The myeloid axis, which was nominal at best
(Holm p = 0.076 in one sorted co-culture), is now supported by an independent design: the genes
whose myeloid-niche effects replicated across patients can be switched on in tumour cells by the
cytokine that myeloid cells supply, with no myeloid cells present. Two of the three axes with
enough genes to test are now backed by induction data in tumour cells alone; the fibroblast axis
is not, and is reported as open.

As in stage 3d, this shows that the genes are inducible in tumour cells, not that neighbouring
myeloid cells induce them in tissue, and it does not rule out a spillover contribution.
