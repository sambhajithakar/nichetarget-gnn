# Stage 3e results: a ranking aimed at the evaluation metric does not beat the meta-analysis

Plan: `PRESPECIFIED_STAGE3E.md` (commit c14ff47, pushed before this evaluation).
Run: 2026-12-23. Script: `scripts/transniche/stage3e.py`. No raw data re-read.

## Selection (22 training tumours, leave-one-tumour-out)

| candidate | LOO median replication of the top 50 |
|---|---|
| C1 = M2, fixed-effect z | 0.61 |
| C2 ERR-analytic | 0.66 |
| C3 ERR-empirical | 0.66 |
| C4 ERR-shrunk | 0.66 |

C2, C3 and C4 were within one percentage point of each other, so by the pre-specified
tie rule the lowest-numbered of them, **C2**, was carried forward as M5.
highest LOO median C2 (0.660); within 1 pt: ['C2', 'C3', 'C4']; chosen C2

M5 and M2 share 38 of their top 50 pairs.

## Confirmatory tests

| set | n | M5 | M2 | chance | median diff | better/worse | p | Holm p | supported |
|---|---|---|---|---|---|---|---|---|---|
| lockbox | 22 | 0.72 | 0.67 | 0.12 | +0.02 | 13/8 | 0.156 | 0.156 | no |
| external | 6 | 0.79 | 0.80 | 0.25 | +0.02 | 4/1 | 0.062 | 0.125 | no |

## Reading

Aiming the ranking at the evaluation metric rather than at the sign of the effect recovers what
M3 lost: M5 reaches the same median replication as the gradient-boosting ranker (72%) while being
a closed-form expression with no training and no gene embeddings. But it still does not beat the
plain fixed-effect meta-analysis by the pre-specified test: 13 of 22 lockbox tumours improved,
p = 0.16, and in the six external tumours the medians are the same within noise.

Counting stage 3e, five ranking criteria have now been compared with M2 on the same endpoint
(M3, M4 in stage 3; four candidates reduced to one in stage 3e). None beat it. The practical
conclusion of the paper is unchanged and, if anything, firmer: for this endpoint a 22-patient
fixed-effect meta-analysis is hard to improve on, and the gain from more patients is far larger
than the gain from a better estimator.

The 22 lockbox tumours had already been opened for stage 3, so this is a post-lockbox test and is
reported as such.
