# TransNiche results (12 Dec 2026)

Plan: `PRESPECIFIED_TRANSNICHE.md` (commit 75366dd, pushed before analysis). Code freeze: `FREEZE.md` (commit f07497f,
before any lockbox or external tumour was opened). Deviations logged before lockbox access: `DEVIATIONS.md`.
Data: GSE348499 (44 TNBC pre-treatment core biopsies, Xenium 5K), seeded split 22 Train-T / 22 Lockbox-T; external
GSE350571 (6 primary breast tumours, Xenium 5K). All 50 tumours passed QC. Universe U = 991 genes x 5 niche axes =
4,955 (gene, niche) pairs. Numbers: `eval/`.

## Headline (honest)

1. **The proposed ranking criteria did not beat the standard one.** Ranking by predictive probability in a new patient
   (M3) replicated *less* often than ranking by fixed-effect meta-analysis z (M2): median 61% vs 67% of top-50 pairs
   replicated per lockbox tumour (worse in 19/22; H1a not supported). The AI ranker (M4, gradient boosting + GenePT
   LLM embeddings) was 72% vs 67% (better in 11, worse in 6; p = 0.28, Holm 0.57; H1b not supported). External
   cohort: same pattern (M2 80%, M3 73%, M4 82%; n = 6).
2. **Learning from other patients is what matters (H2 supported).** For a new tumour analysed alone, its own top-50 hits
   by z are a poor guide to which hits hold in other patients (median AUROC 0.65). The TransNiche-AI model, which adds
   a prior learned from 22 reference patients, reaches AUROC 0.93 (better in all 22 lockbox tumours; Holm p < 1e-6).
   External: 0.81 vs 0.66 (better in 5/6, p = 0.031, Holm 0.094). **But the prior alone does as well** (predictive probability
   from the reference cohort: AUROC 0.93; AI vs prior p = 0.66), and **GenePT LLM embeddings add nothing**
   (no-LLM model 0.95). The gain comes from the cross-patient random-effects prior, not from the AI or the LLM.
3. **Single-patient nomination fails, multi-patient nomination replicates.** Single-tumour top-50 lists replicated in a
   median 41% of pairs per lockbox tumour vs 67-72% for any multi-patient method (chance 12%). Rank agreement of a
   single tumour's effects with the lockbox consensus: Spearman 0.30; of the 22-patient meta-analysis: 0.66.

## Post hoc (not pre-specified; run after the lockbox results)

4. **Pooled significance is a mirage for transfer.** Of 757 (gene, niche) effects significant in the pooled 22-patient
   model (BH q < 0.05), 672 (89%) have < 80% predictive probability of being positive in a new patient; 354 have
   I^2 > 0.75. Median I^2 over all pairs 0.72.
5. **What replicates is mostly genes that neighbouring non-malignant cells express more.** 100% of the top-50 genes of
   every multi-patient method are expressed more highly in a non-malignant lineage than in malignant cells (59% of the
   universe). Restricted to malignant-specific genes (2,015 pairs), replication drops to 13-17% (chance 9%) and sign
   concordance of the top-50 to 54% (coin flip). Of 443 strong training effects (fixed z > 3), only 21 are in
   malignant-specific genes, and these keep the right sign in only 45-67% of lockbox tumours even at high expression,
   versus 69-70% for non-malignant-higher genes. The per-gene neighbour-spill covariate did not change replication
   (S2: M3 vs M3-nospill, p = 0.26). Residual segmentation spillover, or genuine induction of shared immune/stromal
   programmes (e.g. interferon genes near T cells), cannot be told apart with these data; a transwell co-culture
   (no cell contact) can (see wet-lab proposal).

## Secondary

- S5 public evidence (no wet lab): top-50 genes of every multi-patient method are enriched for Open Targets tractability
  (93% vs 77% universe; M3 p = 0.011) and M3 for Open Targets breast association (50% vs 36%, p = 0.044), but depleted
  for DepMap dependency in 22 TNBC lines (2-3% vs 23%; niche-induced genes are not cell-autonomous essentials in
  monoculture, as expected).
- S6 (exploratory): mean niche effect of M3 top-50 not associated with pCR vs RD (p = 0.34).
- S7 GenePT ablation: no gain on any endpoint.
- S4 (cross-cohort GSE311609) not run (D5).

## What this means

The usable, pre-specified contribution is the cross-patient transferability prior (H2): given a reference cohort, it
tells which hits from a new single tumour will hold in other patients (AUROC 0.93 vs 0.65). Neither a new ranking
criterion nor AI/LLM features improved target ranking itself. The post hoc finding that reproducible spatial niche
"targets" are dominated by genes expressed by neighbouring non-malignant cells is a strong caution for spatial target
discovery and should be presented as post hoc.
