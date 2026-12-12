# Stage 3b: do public in-vitro experiments show induction of the replicated niche genes in tumour cells? (pre-specified)

Written 12 Dec 2026 before any of the data below were analysed (CytoSig signature file and GSE304137 file list only
inspected for format and design). Committed and pushed before analysis.

## Question
Stage 3 found that (gene, niche) effects that replicate across TNBC patients are almost all in genes expressed more by the
neighbouring non-malignant cells. Real induction in tumour cells and transcript spillover cannot be separated in imaging
data. Public in-vitro data measure cells without segmentation, so they can test the induction explanation.

## Gene sets (frozen stage-3 lists, results/transniche/train/train_summary.json)
G_axis = genes in the union of the M2, M3 and M4 top-50 pairs for that niche axis. Axes tested: T/NK, myeloid, fibroblast
(B/plasma and endothelial have too few pairs; reported descriptively only). Background: the other genes of the stage-3
universe (991 genes) present in each dataset.

## Test A: CytoSig cytokine-response signatures (Jiang et al., Nat Methods 2021; github data2intelligence/CytoSig,
signature.centroid; consensus log fold changes of cells treated in vitro with a cytokine)
Partner cytokines fixed now: T/NK -> IFNG; myeloid -> mean of TNFA, IL1B, IL6, OSM; fibroblast -> TGFB1.
Statistic: one-sided Mann-Whitney U, G_axis response > background response; Holm over the three axes.
Negative control (descriptive): each set against a mismatched cytokine (T/NK set vs TGFB1; myeloid set vs TGFB1;
fibroblast set vs IFNG).
Limitation fixed in advance: CytoSig pools many treated cell types, not only tumour cells.

## Test B: GSE304137 (MDA-MB-231 3D spheroids alone, THP-1 M1 or M2 macrophages alone, and mixed co-culture spheroids;
4 replicates each; bulk RNA-seq, not sorted)
Because co-culture spheroids are unsorted mixtures, a raw fold change versus tumour-alone is inflated for genes that the
macrophages express (the in-vitro analogue of spillover). Mixture-null: mean CPM of the co-culture is fitted as
a * tumour-alone + b * macrophage-alone (non-negative least squares over genes with mean CPM >= 1 in any group). Induction
residual r_g = log2((coc_g + 1) / (a * T_g + b * M_g + 1)).
Primary: myeloid set residual > background residual, one-sided Mann-Whitney, for M1 and M2 co-culture separately, Holm over 2.
Secondary (descriptive): raw log2 fold change co-culture vs tumour-alone for the myeloid set (expected inflated by mixing);
T/NK set residual in the M1 co-culture (M1 macrophages were polarised with IFN-gamma).

## Decision rule
"Induction supported" for an axis if Holm-adjusted p < 0.05 and the median of the set exceeds the background median.
All results reported. Not a substitute for the proposed transwell experiment.
