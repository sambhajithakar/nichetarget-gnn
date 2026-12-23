# Stage 3e (pre-specified): can any ranking beat the 22-patient fixed-effect meta-analysis?

Written and pushed before the lockbox or external replication matrices were touched for this stage.
Date: 2026-12-23.

## Motivation

In stage 3 neither proposed ranking beat M2 (fixed-effect meta-analysis) on the primary
endpoint: M3 (predictive probability that the effect is positive in a new tumour) was worse
(61% vs 67%) and M4 (gradient boosting with GenePT embeddings) was numerically better but not
significantly so (72% vs 67%, p = 0.28). A post hoc reading of that result is that M3 was
aimed at the wrong quantity: the endpoint rewards a pair that is **positive and nominally
significant** in a new tumour, which depends on the effect size *and* on the precision with
which that tumour measures the pair, whereas M3 ranked by P(effect > 0) alone.

Stage 3e asks whether a ranking aimed directly at the evaluation metric beats M2.

## Data

Only the stored per-tumour niche-effect fits are used (`work/effects/{train,lockbox,external}/*.npz`,
`beta`, `se` per gene x niche axis), the same universe U of 991 genes x 5 axes = 4,955 pairs and the
same QC gate as stage 3. No raw data are re-read and no model is re-trained.

## Candidate rankings (fixed here, before any evaluation)

All are computed from the 22 training tumours only.

* **C1 = M2** (reference): rank by fixed-effect inverse-variance z.
* **C2 ERR-analytic**: rank by the analytic probability that the pair replicates in a new tumour,
  P = Phi((mu - 1.645 * s_new) / sqrt(tau2 + s_new^2)), with mu and tau2 from the DerSimonian-Laird
  random-effects fit over the training tumours and s_new the geometric mean of the training standard
  errors for that pair. This differs from M3 by including the significance threshold and the
  expected precision of a new tumour.
* **C3 ERR-empirical**: rank by the fraction of the 22 training tumours in which the pair is
  positive with one-sided p < 0.05 (ties broken by the fixed-effect z).
* **C4 ERR-shrunk**: rank by the mean of the C2 and C3 percentile ranks.

## Selection rule (training only)

Each candidate is evaluated by leave-one-training-tumour-out: the ranking is rebuilt from the other
21 tumours and its top 50 pairs are scored by the replication rate in the held-out tumour. The
candidate with the highest median LOO replication rate over the 22 training tumours is carried
forward as **M5**. If two candidates are within 1 percentage point, the simpler one (lower number)
is chosen. No lockbox or external data are looked at before M5 is fixed.

## Confirmatory test

* **Primary (H3a)**: M5 vs M2, replication rate of the top 50 pairs per lockbox tumour,
  one-sided Wilcoxon signed-rank over the 22 lockbox tumours.
* **Secondary (H3b)**: the same comparison over the 6 external tumours (GSE350571).
* Holm adjustment over the two tests. Supported if the adjusted p < 0.05 and the median
  difference is positive.

## Honest limitation, stated in advance

The 22 lockbox tumours were already opened once, for stage 3. This stage is therefore a
**post-lockbox** confirmatory test, not a fresh lockbox test, and it will be reported as such.
The six external tumours were also already used once. The design of M5 uses the training tumours
only, so neither set influenced the method, but the usual caution about repeated use of the same
held-out data applies and the stage-3 results are not restated as independent of it.

## Reporting rule

The result is reported whichever way it goes, including if every candidate loses to M2. The number
of candidates (4) and of confirmatory tests (2) is fixed here so that the multiplicity can be stated.
No claim already in the manuscript is changed by this stage.
