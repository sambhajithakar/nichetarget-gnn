# Deviations and implementation choices (logged before any lockbox or external tumour was analysed)

12 Dec 2026, after the Train-T fit, before code freeze:

- D1 Two panel versions in GSE348499 (5,001 vs 5,101 genes; 4 of 22 Train-T tumours have 5,001). All Train-T analyses
  use the 5,001 genes shared by every Train-T tumour. Universe U = 991 genes (4,955 pairs).
- D2 A lineage absent from a tumour (cluster-level typing) gives an all-zero niche axis. That axis is reported as
  missing (NaN) for the tumour: excluded from its meta-analysis and counted as "not replicated" in a lockbox tumour.
  Seen in Train-T: B/plasma absent in 3, fibroblast in 3, T/NK in 1 tumour. The pre-specified cluster-level typing is
  coarse (k = 20); this is a limitation shared by all methods.
- D3 H2 model training (not fully specified in the plan): for each training tumour j, priors (mu, tau, I^2,
  predictive probability) come from a seeded random half (10) of the other training tumours and the label
  ("replicates in >= 50%") from the remaining 11, so labels never reuse prior tumours. Training rows = tumour j's
  pairs with z > 1.96. At lockbox time priors come from all 22 Train-T tumours, labels from the other 21 lockbox tumours.
- D4 S2 no-spill comparison uses M2 and M3 rankings (M1 would need another raw-data pass).
- D5 S4 (GSE311609 cross-cohort) deferred; raw files are not on local disk. Reported as not done if not run.
- D6 Added a descriptive check (no test): malignant specificity of each method's top-50 genes, because the Train-T
  top lists contain genes also expressed by myeloid cells (residual spillover risk).
- D7 GenePT ada-002 embeddings read through a restricted unpickler and stored as npz (content unchanged).
  Coverage of U: 99.5%.
- D8 DepMap: depmap.org downloads need a browser check from this environment; used the same Zenodo DepMap export
  as earlier project analyses (10.5281/zenodo.17161166, combined_model_crispr_data.csv). TNBC lines fixed in
  scripts/transniche/evidence.py (22 lines; those present in the file are used).
- 12 Dec 2026: in-place z-scoring in cluster_and_type (identical result, lower memory) after the external run of GSM10116354 ran out of memory; the two external tumours already processed were not rerun.

## Disclosures added after the results (12 Dec 2026, 04:30 UTC)

- D9 Timing: the plan header says "00:55 UTC"; the GitHub activity record shows the plan commit 75366dd pushed at
  00:48:43 UTC (branch creation), the code freeze f07497f at 01:05:11 UTC and the results 5d4ef71 at 01:31:08 UTC.
  The header time was an estimate written into the file; the activity record is authoritative.
- D10 Lockbox exposure: lockbox tumour P10 (GSM10073485) was the file opened before the plan to read the gene list,
  and after the plan was pushed it was also used once as a timing and debugging test of the effects code (its top
  niche genes were printed). No parameter or rule was changed after that test. Sensitivity without P10 (21 lockbox
  tumours): M3 0.64 vs M2 0.68 (H1a p = 0.999), M4 0.72 vs M2 0.68 (H1b p = 0.28), H2 AUROC 0.93 vs 0.64
  (p = 4.8e-7). Conclusions unchanged.

## D11 (Stage 3b, 12 Dec 2026)
GSE304137 provides FPKM only (no counts). The plan said CPM; FPKM was used, with the expression filter as mean FPKM >= 1.
Per-gene length factors are constant across samples, so the mixture model is still linear per gene; NNLS weights genes
slightly differently. Decided before looking at any result.

## Stage 3f (2026-12-23)

The plan named GSE203119 as one of the two TGF-beta series for H4b. On opening it, the matrix
quantifies NONCODE lncRNA features only (96,411 NONHSAG identifiers, no protein-coding genes), so
none of the fibroblast-set genes is present and the series cannot contribute to the test. It was
dropped, and H4b was run on GSE154646 alone. No replacement series was added, because choosing one
after seeing a result would break the design. The consequence is that H4b rests on two colon cancer
cell lines in eight conditions and is underpowered; this is stated with the result.
