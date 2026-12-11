# Exploratory analyses added in the FIG revision (v9, 11 December 2026)

All analyses here were defined after the confirmatory results of both stages were known; they are exploratory (post hoc).
They read the saved per-gene scores in results/ (and, for E, the saved Rep1 model) and need no new data.

| Script (scripts/v9/) | Output (results/revision_v9/) | Analysis |
|---|---|---|
| v9_posthoc.py | stage1_tieaware_vs_rep1.csv, C_allpairs_stage1.csv, D_common_universe_stage1.csv, G_readout_vs_overlap.csv, v9_posthoc_results.json | tie-aware stage-1 overlaps with bootstrap CIs; C all-pair concordance; D common candidate set without read-out genes; G read-out agreement; stage-2 CIs and tests |
| v9_posthoc_H.py | H_*.csv, H_results.json | H niche-maximum vs global efficacy |
| v9_within_donor_W.py | W_B1_within_donor.csv | W three sections of donor B1 |
| inhibition_dose.py | E_scores/alpha_*.csv, E_partial_inhibition.json | E 25/50/75/100% inhibition on Rep1 (model 0) |
| make_fig2_v9.py | (figure) | corrected Fig. 2: tie-aware overlaps, unrestricted DE in panel c |
| (inline, see manuscript Table S17) | stage2_evidence_enrichment.csv | pre-specified stage-2 secondary endpoint |

Run from the repository root, e.g. `python3 scripts/v9/v9_posthoc.py --repo . --out results/revision_v9`.
inhibition_dose.py needs the prepared Rep1 pickle (scripts/prepare_data.py xenium ...) and lr_pairs_human.csv.

Not performed (require retraining on raw GEO data): A, stage 1 on the 180 genes of stage 2
(prepare_gse311609.py --genes results/revision/G180_genes.txt, then run_xenium.py per section);
B, three-marker vs SERPINA3-only state split on the same sections; F, seeds 2 and 3 on each GSE350571 tumour
(run_xenium.py --seed 2/3 with the stage-2 settings).
