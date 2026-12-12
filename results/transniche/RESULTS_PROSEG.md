# Stage 3c results: Proseg re-segmentation (plan PRESPECIFIED_PROSEG.md, commit 2f945bb, pushed before any run)

8 lockbox tumours (P93, P10, P99, P45, P65, P78, P59, P84), all completed (13-84 min each; Proseg 3.2.0, 4 threads).
Script scripts/transniche/proseg_compare.py; outputs in proseg/.

| | Original segmentation | Proseg | Test |
|---|---|---|---|
| P2 positive control: marker contamination in malignant cells (median) | 6.2e-4 | 5.2e-4 | lower in 8/8, p = 0.008 (holds) |
| P1 primary: M2 top-50 replication (median) | 50% | 44% | lower in 6, higher in 0, equal 2; p = 0.016; median drop 5 points |
| M3 top-50 (secondary) | 48% | 42% | p = 0.11 |
| M4 top-50 (secondary) | 52% | 46% | p = 0.078 |

Per-pair effects of the M2 top 50: median Spearman rho between segmentations 0.70 (all pairs 0.53); median effect size
after Proseg 0.76 of the original. 97% of the top-50 genes remained more highly expressed in a non-malignant lineage.

Verdict by the pre-specified rule: "largely robust to re-segmentation" (median drop 5 < 10 points), although the drop is
consistent (no tumour improved; p = 0.016). Reading: re-segmentation lowered marker contamination in every tumour and
removed a small, consistent part of the replicated niche signal (about a quarter of the effect size, 5 points of
replication), but most of the signal survived. So segmentation spillover explains part, not most, of the replicated
niche effects; the rest is either real induction or contamination that Proseg also does not remove (Proseg lowered the
contamination index by a median of only 17%, range 12-29%). Proseg runs used one seed per tumour and cell numbers fell by 1-15%.
