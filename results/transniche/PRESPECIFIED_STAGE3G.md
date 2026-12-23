# Stage 3g (pre-specified): does the cross-patient result hold in a second cancer type?

Written and pushed before any NSCLC expression file was downloaded. Date: 2026-12-23.

## Question

Stages 1 to 3 are all breast cancer. If the finding is a property of spatial target ranking rather
than of breast tumours, the same pattern should appear in another cancer type: single-patient niche
rankings should replicate poorly in a new patient, a multi-patient ranking should replicate much
better, and a prior from other patients should predict which of a patient's own hits transfer.

## Data

GSE311609, the six primary non-small-cell lung cancer patients profiled with the Xenium Prime 5K
panel (GSM9509134, GSM9509135, GSM9509136, GSM9509137, GSM9509138, GSM9509139 = patients L1, L3, L5,
L6, L7, L8), one section each. The breast samples of this series were used in stage 1 and are not
reused here. Only `cell_feature_matrix.h5` and `cells.parquet.gz` are downloaded.

## Method

Unchanged from stage 3 and run by the same code (`nichetarget/transniche.py`,
`scripts/transniche/run_effects.py`): per-tumour clustering into 20 k-means clusters, lineage
assignment by the marker sets fixed in `PRESPECIFIED_TRANSNICHE.md`, and, in malignant cells, the
regression of log-normalised expression on the five niche-axis fractions among the 15 nearest cells,
adjusted for library size and the gene-specific spill covariate, with cluster-robust standard errors
over 200-micrometre tiles. The same QC gate is applied.

Universe: genes detected in at least 10% of malignant cells in at least half of the six lung tumours;
the unit is a (gene, niche axis) pair, as before.

## Hypotheses

* **H5a (primary)**: leaving each lung patient out in turn, the top 50 pairs of a five-patient
  fixed-effect meta-analysis replicate in the held-out patient more often than that patient's own
  top 50 built from a single other patient (M2 versus M0), one-sided Wilcoxon over the six patients.
* **H5b (primary)**: a prior from the other five patients predicts which of a patient's own top-50
  hits replicate in at least half of the remaining patients better than the patient's own z
  (AUROC; one-sided Wilcoxon over the six patients). This is the lung version of H2.
* Holm adjustment over H5a and H5b.
* **Secondary, descriptive**: the replication rate of the 50 pairs selected in the 22 breast training
  tumours when they are evaluated in the lung patients, against the lung chance rate. This asks
  whether a breast-derived ranking transfers across tissues, and is reported without a hypothesis test
  beyond the comparison with chance.

## Limits stated in advance

Six patients and one section each is a small cohort; the lockbox design of stage 3 cannot be repeated
with it, so stage 3g is an external replication of the pattern, not a second confirmatory study, and
will be labelled that way. If the lung data fail QC or the universe has fewer than 200 genes, the
stage is reported as not evaluable rather than adjusted.

## Reporting rule

Reported whichever way it goes. Nothing in the existing manuscript is changed if the result is
negative; the breast conclusions stand on their own data.
