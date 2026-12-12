# TransNiche: ranking spatial niche targets by their probability of transferring to a new patient (pre-specified)

Written 12 Dec 2026 (00:55 UTC), before any expression data of GSE348499 were analysed (one training-set file,
P10, was opened only to read its gene list: 5,101 genes). Committed and pushed before any analysis run, so the
timestamp is public. The lockbox tumours listed in `split.tsv` are not opened until `FREEZE.md` (code commit hash)
is committed; the lockbox script refuses to run without it.

## Why

Our earlier work showed that spatial target rankings built in one breast tumour do not transfer to other
patients (17 donors, GSE311609; six unseen Xenium 5K tumours, GSE350571), and that neither a GNN nor a
contamination-aware read-out fixed this. Existing nomination methods (single-sample DE, pooled-cell models,
GNN counterfactuals, LR-communication) all rank by effect size or significance *within the data in hand*.
None ranks by what a drug developer needs: the probability that the niche effect is present *in the next
patient*. TransNiche makes that the ranking criterion and tests, on patients never used for development,
whether it nominates targets that replicate more often than the usual criteria.

## Data

- **Train-T / Lockbox-T**: GSE348499 (Navin lab; Xenium 5K, 5,101 genes; pre-treatment fresh-frozen core biopsies,
  44 triple-negative breast cancers; outcome pCR 25 / RD 19). Seeded split (numpy default_rng(20261212), GSMs
  sorted, stratified by outcome): Train-T 22 (13 pCR, 9 RD), Lockbox-T 22 (12 pCR, 10 RD). `split.tsv`.
  Files used: `*_cell_feature_matrix.h5`, `*_cells.parquet.gz`, read from GSE348499_RAW.tar by byte range.
- **External lockbox E**: GSE350571, six primary breast tumours (Xenium 5K; non-TNBC/mixed), not used for
  development of this method (used before only for the GNN stage-2 test).
- **Cross-cohort (secondary)**: GSE311609 17 donors (280-gene panel), genes shared with 5K.
- Public evidence (secondary): DepMap CRISPR gene effect (latest public release reachable; TNBC/basal breast
  lines from Model.csv), Open Targets Platform breast carcinoma associations and tractability (API),
  GenePT LLM gene embeddings (Zenodo 10.5281/zenodo.10833191, text-embedding-ada-002 of NCBI/UniProt summaries).

## Pre-processing (fixed)

1. Cells with >= 20 counts. Log-normalise y = log1p(1e4 * count / total).
2. Clustering per tumour: z-scored log counts of the 2,000 most variable genes, PCA 20, k-means k = 20, 5 restarts,
   seed 0.
3. Lineage of each cluster = argmax of mean z-score of fixed marker sets:
   epithelial/malignant {EPCAM, KRT8, KRT18, KRT19, KRT7, KRT5, KRT17}; fibroblast {COL1A1, COL1A2, DCN, LUM, PDGFRA};
   myeloid {CD68, CD163, CSF1R, LYZ, C1QB}; T/NK {CD3E, CD2, CD8A, NKG7, GZMA}; B/plasma {MS4A1, CD79A, MZB1, JCHAIN};
   endothelial {PECAM1, VWF, CDH5}; perivascular {RGS5, MYH11, ACTA2}. Markers absent from a panel are skipped.
   Malignant = epithelial lineage (TNBC core biopsies; normal epithelium is not separated, stated as a limitation).
4. Neighbours: 15 nearest cells (centroids). Niche axes k = fraction of neighbours that are fibroblast, myeloid,
   T/NK, B/plasma, endothelial (5 axes).
5. Tumour QC: >= 1,000 malignant cells and >= 5% non-malignant cells; failures reported and excluded.

## Per-tumour niche effects (fixed)

For each gene g, in malignant cells: y_g ~ 5 niche fractions + log total counts + spill_g, where spill_g = mean y_g of
the non-malignant cells among the 15 neighbours (contamination covariate; segmentation spillover). OLS via
Frisch-Waugh; standard errors cluster-robust with clusters = 200 um square tiles. Output per (g, k, tumour):
beta, SE, z, one-sided p (beta > 0). Direction: positive only (gene higher in malignant cells near cell type k
= niche-induced candidate).
Gene universe U: genes detected (count > 0) in >= 10% of malignant cells in >= 50% of Train-T tumours, decided on
Train-T only. Unit of ranking: (gene, axis) pair.

## Methods (all fitted on Train-T only; top N = 50 pairs)

- M0 single-tumour: rank by z in one training tumour (one ranking per tumour; summary = median over tumours).
- M1 pooled: all Train-T malignant cells, tumour fixed intercepts, z of the pooled coefficient.
- M2 fixed-effect meta-analysis: inverse-variance z across Train-T tumours.
- **M3 TransNiche-RE (proposed)**: random-effects meta-analysis (REML) per pair -> mu, tau^2; score = predictive
  probability that the effect is positive in a new tumour, Phi(mu / sqrt(tau^2 + s_med^2)), s_med^2 = median SE^2
  across Train-T. Ties broken by mu.
- **M4 TransNiche-AI (proposed)**: HistGradientBoostingClassifier (max_iter 300, learning_rate 0.05,
  max_leaf_nodes 15, l2 1.0, seed 0; no tuning) predicting whether a pair replicates in a held-out training tumour
  (beta > 0 and p < 0.05), trained leave-one-tumour-out over Train-T. Features: mu, tau, I^2, quantiles (10/50/90)
  of per-tumour z, fraction of tumours with z > 1.96, mean expression and detection rate in malignant cells,
  malignant-specificity ratio (malignant mean / max other-lineage mean), spill coefficient, niche-axis one-hot,
  32 PCs of the GenePT embedding (PCA fitted on U). Final model refit on all leave-one-out rows; score = predicted
  probability.
- M4-noLLM: M4 without GenePT features (ablation). M3-nospill: M3 without the spill covariate (ablation).

## Hypotheses (unit = lockbox tumour; Holm correction over H1a, H1b, H2)

Replication rate R_j(M) = fraction of method M's top-50 pairs with beta > 0 and one-sided p < 0.05 in lockbox
tumour j. Chance = the same rate over all pairs in U.

- **H1a** (statistical criterion): R(M3) > R(M2), one-sided Wilcoxon signed-rank over the 22 Lockbox-T tumours.
- **H1b** (AI): R(M4) > R(M2), same test.
- **H2** (single-sample deployment): for each lockbox tumour j, its own top-50 pairs by z (M0 rule). Label = pair
  replicates (beta > 0, p < 0.05) in >= 50% of the other 21 lockbox tumours. AUROC of the M4 model applied with
  tumour-j features (tumour-j z and expression features + Train-T mu/tau/I^2 + GenePT) vs AUROC of tumour-j z alone;
  one-sided Wilcoxon over tumours (tumours with no positive or no negative labels dropped, reported).
Supported = Holm-adjusted p < 0.05 and median paired difference > 0. All results reported whatever the outcome.

## Secondary (reported, no claims of confirmation)

S1 Heterogeneity atlas: distribution of I^2 and tau over U x axes in Train-T and Lockbox-T; fraction of pairs that
   are pooled-significant (M1, BH q < 0.05) but have predictive probability < 0.8 ("pooled mirage").
S2 Spillover: M3 vs M3-nospill replication; fraction of M1 top-50 that lose significance with the covariate.
S3 External: H1a/H1b replication rates in the six GSE350571 tumours (genes shared; Train-T fit unchanged).
S4 Cross-cohort: M3 fitted on GSE311609 (shared genes) -> replication in Lockbox-T and E.
S5 Public evidence for top-50 genes of M0/M1/M2/M3/M4: DepMap dependency (median Chronos < -0.5 in TNBC/basal breast
   lines), Open Targets breast association (> 0.1), tractability (SM or AB bucket); Fisher tests vs universe.
S6 Clinical (exploratory): per-tumour mean beta of the M3 top-50 vs pCR/RD in Lockbox-T (Wilcoxon). The source
   study (Navin et al., Nature 2026) already models chemotherapy response; we make no predictive claim.
S7 GenePT ablation: M4 vs M4-noLLM on H1b and H2 endpoints.

## Deviations

Any deviation is logged in `DEVIATIONS.md` with date and reason before results are written.
