# Stage 3c: does transcript re-segmentation (Proseg) remove the replicated niche effects? (pre-specified)

Written 12 Dec 2026 before any re-segmentation was run or any re-segmented data were seen. The transcript file of one
tumour (P93) was opened only to read its column names and row count. Committed and pushed before analysis.

## Question
Stage 3 found that replicated niche effects in malignant cells are almost all in genes expressed more by neighbouring
non-malignant cells (spillover or real induction). Proseg (Jones et al., Nat Methods 2025) is a probabilistic,
transcript-based cell segmentation method that reassigns transcripts to cells and reduces mis-assignment between
neighbouring cells. If the effects are mainly segmentation spillover, they should weaken after re-segmentation.

## Tumours (fixed by a compute rule, not by results)
The 8 lockbox tumours of GSE348499 with the smallest transcripts.parquet files: P93, P10, P99, P45, P65, P78, P59, P84.
(P10 was used for a timing test in stage 3 and is disclosed in DEVIATIONS.md.) If a run fails or exceeds 4 h, the tumour
is reported as missing; no replacement.

## Processing
- Proseg from crates.io (version recorded), Xenium mode (`--xenium`), default settings except transcript quality
  filter qv >= 20 to match the Xenium count matrix. Output: per-cell counts and centroids.
- Counts are written into a cell_feature_matrix-style file and passed UNCHANGED through the frozen stage-3 code
  (nichetarget/transniche.py tumour_effects: MIN_COUNTS, lineage typing, 15-NN niche fractions, spill covariate,
  CR1 tile SEs). Comparison is with the existing original-segmentation lockbox results for the same 8 tumours.

## Endpoints
P1 (primary): per tumour, the fraction of the frozen M2 top-50 pairs that replicate (effect > 0, one-sided p < 0.05)
with Proseg minus that with the original segmentation. One-sided Wilcoxon signed-rank (original > Proseg) over the 8
tumours. "Spillover contributes materially" if p < 0.05 AND median drop >= 10 percentage points. A median drop < 10 points
is reported as "largely robust to re-segmentation" (n = 8 cannot prove equivalence).
P2 (positive control, must hold for P1 to be read as a spillover test): contamination index = share of malignant-cell
counts from the non-malignant marker genes of the frozen lineage marker sets (fibroblast, myeloid, T/NK, B/plasma,
endothelial). Proseg vs original, two-sided Wilcoxon over the 8 tumours. If Proseg does not lower it (median change >= 0),
P1 cannot be interpreted as a test of spillover, and we say so.
Secondary (descriptive): P1 for M3 and M4 top-50; Spearman correlation of per-pair effects (top-50 and all pairs)
between segmentations; fraction of top-50 genes still more expressed in a non-malignant lineage after Proseg; number of
cells and malignant cells.

All results will be reported, whatever their direction.
