# Stage 3g results: the cross-patient finding repeats in lung cancer

Plan: `PRESPECIFIED_STAGE3G.md`, pushed before any NSCLC file was downloaded. Run 2026-12-23.
Data: GSE311609, six primary NSCLC patients on the Xenium Prime 5K panel (L1, L3, L5, L6, L7, L8),
one section each. All six passed the stage-3 QC gate. Universe 1118 genes,
5590 (gene, niche) pairs. Same code as stage 3, no parameter changed.

## Per patient

| patient | M2 (5-patient meta-analysis) | M0 (single other patient, median) | chance | positives for H5b | AUROC own z | AUROC prior |
|---|---|---|---|---|---|---|
| GSM9509134 | 0.54 | 0.46 | 0.15 | 15 | 0.42 | 0.85 |
| GSM9509135 | 0.40 | 0.24 | 0.10 | 16 | 0.63 | 0.96 |
| GSM9509136 | 0.54 | 0.48 | 0.16 | 10 | 0.39 | 0.92 |
| GSM9509137 | 0.48 | 0.46 | 0.19 | 11 | 0.47 | 0.87 |
| GSM9509138 | 0.12 | 0.20 | 0.10 | 8 | 0.30 | 0.91 |
| GSM9509139 | 0.42 | 0.18 | 0.09 | 14 | 0.38 | 0.90 |

## Hypotheses

* **H5a**: the five-patient meta-analysis replicated in the held-out patient in
  45% of its top 50, against
  35% for a ranking from a single other patient
  (chance 12%), better in
  5 of 6 patients, one-sided Wilcoxon p = 0.094,
  Holm 0.094. The direction and the size of the gap match breast
  (41% single patient against 61-72% across 22 patients), but with six patients the test does not
  reach significance; **not supported** at the pre-specified threshold.
* **H5b: SUPPORTED.** A prior from the other five patients predicted which of a patient's own top-50
  hits replicate elsewhere far better than the patient's own statistics: median AUROC
  0.90 against 0.41,
  one-sided Wilcoxon p = 0.016, Holm 0.031.
  This is the paper's main positive claim, reproduced in a different cancer type by the same code.
  As in breast, a patient's own z is no better than chance for this question (median 0.41).

## Secondary, descriptive: do the breast rankings transfer to lung?

44 of the 50 (gene, niche) pairs selected in the 22 breast
training tumours exist in the lung universe. They replicated in a median of
55% of the six lung patients, against a lung chance
rate of 12%. A ranking learned in breast cancer
therefore carries much of its signal into lung cancer, which fits the reading that the replicating
niche effects are shared immune and stromal programmes rather than tumour-type-specific biology,
and is consistent with the spillover component too.

## Status

Six patients, one section each, no lockbox: this is an external replication of the pattern, not a
second confirmatory study, and is reported as such.
