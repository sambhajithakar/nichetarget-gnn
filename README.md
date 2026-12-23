# NicheTarget-GNN / TransNiche

Code, analysis plans and results for the manuscript *Artificial Intelligence and Machine Learning
for Spatial Target Ranking in Breast Cancer: Within-Tumour Stability Does Not Ensure Cross-Patient
Reproducibility of a Graph Neural Network* (Thakar and Ghorpade; under review), and a small command
line tool that runs the cross-patient workflow on any 10x Xenium dataset.

License: MIT. Please cite the archived release: Zenodo concept DOI
[10.5281/zenodo.23349189](https://doi.org/10.5281/zenodo.23349189), which always resolves to the
latest version (see `CITATION.cff`).

> **What this is for.** Spatial transcriptomics is often used to nominate drug targets for malignant
> cells inside their niche, usually from one tumour. This repository measures whether such a ranking
> holds in the next patient, and provides a ranking that transfers, together with the checks that
> tell you when a replicating effect is an artefact rather than biology.

## Install

```bash
git clone https://github.com/sambhajithakar/nichetarget-gnn
cd nichetarget-gnn
pip install -e .            # numpy, scipy, pandas, h5py, pyarrow, scikit-learn
pip install -e '.[gnn]'     # adds PyTorch, needed only for the graph neural network
transniche --help
```

## Quick start

```bash
transniche effects  --data xenium_dir --out effects      # per-tumour niche effects
transniche rank     --effects effects  --out rank        # cross-patient rankings (M2, M3, M5)
transniche evaluate --rank rank --effects held_out --out eval
```

`docs/TUTORIAL.md` walks through the whole thing on six public lung tumours, about 125 MB of
download and ten minutes of compute.

Run the tests with `python3 -m unittest tests.test_cli`, `python3 -I tests/test_npgrad.py` and,
if you have the Xenium data locally, `python3 -I tests/test_h5lite.py`.

## What the three steps do

| Step | What happens |
|---|---|
| `effects` | Per tumour: 20-cluster *k*-means, lineage per cluster from fixed marker sets, then, in malignant cells, OLS of log-normalised expression on the fractions of fibroblast, myeloid, T/NK, B/plasma and endothelial cells among the 15 nearest cells, adjusted for library size and a gene-specific spillover covariate, with standard errors clustered over 200-micrometre tiles |
| `rank` | Over the tumours given: M2 fixed-effect inverse-variance meta-analysis, M3 predictive probability that the effect is positive in a new patient (REML random effects), M5 expected probability that the pair replicates in a new patient under the evaluation rule |
| `evaluate` | For each held-out tumour, the share of a ranking's top 50 (gene, niche) pairs that are positive with one-sided *p* < 0.05 there, against that tumour's chance rate, with one-sided Wilcoxon tests between rankings |

## Layout

| Path | What it is |
|---|---|
| `nichetarget/transniche.py` | Niche effects, random-effects meta-analysis, ranking scores |
| `nichetarget/cli.py` | The `transniche` command line tool |
| `nichetarget/graph.py`, `model.py`, `counterfactual.py` | Niche-aware graph neural network: k-NN graph with ligand-receptor edge features, edge-aware attention with FiLM niche conditioning, in-silico inhibition and selectivity |
| `nichetarget/baselines.py`, `np_*.py` | Differential expression, neighbourhood correlation and ligand-receptor communication baselines; NumPy implementations used for the real data |
| `nichetarget/simulate.py` | Simulator with planted paracrine, intrinsic, non-selective, passenger and decoy genes |
| `scripts/transniche/` | The stage-3 pipeline: `run_effects.py`, `fit_train.py`, `evaluate.py`, `posthoc.py`, `proseg_compare.py`, `invitro.py`, `paracrine.py`, `stage3e.py`, `stage3f.py`, `stage3g.py` |
| `results/transniche/` | Every analysis plan and every result of stage 3, one `PRESPECIFIED_*.md` and one `RESULTS_*.md` per stage, plus `DEVIATIONS.md` |
| `results/replication/`, `results/revision/`, `results/simulation*/` | Stages 1 and 2 and the simulation benchmark |

## Analysis plans

Every stage has a plan that was committed and pushed before the data it tests were opened, and a
results file that reports the outcome whichever way it went:

| Stage | Plan | Question | Outcome |
|---|---|---|---|
| 3 | `PRESPECIFIED_TRANSNICHE.md` | Does a transfer-probability or AI ranking beat a 22-patient meta-analysis? Does a cross-patient prior say which of one patient's hits transfer? | Rankings: no. Prior: yes (AUROC 0.93 against 0.65) |
| 3b | `PRESPECIFIED_INVITRO.md` | Are the replicated genes cytokine-inducible? Does co-culture show induction beyond mixed-in partner mRNA? | Inducible; no residual induction in unsorted co-culture |
| 3c | `PRESPECIFIED_PROSEG.md` | Does probabilistic re-segmentation remove the signal? | Contamination down in 8 of 8, effects 24% smaller, ranking largely holds |
| 3d | `PRESPECIFIED_PARACRINE.md` | Are the genes induced in tumour cells measured alone? | T/NK axis yes (IFN-gamma, 11 of 11 lines); fibroblast no; myeloid nominal |
| 3e | `PRESPECIFIED_STAGE3E.md` | Does a ranking aimed at the evaluation metric beat the meta-analysis? | No (72% against 67%, p = 0.16) |
| 3f | `PRESPECIFIED_STAGE3F.md` | Are the myeloid and fibroblast sets induced by TNF-alpha and TGF-beta in tumour cells alone? | Myeloid yes (16 of 17 lines); fibroblast no |
| 3g | `PRESPECIFIED_STAGE3G.md` | Does the cross-patient result repeat in another cancer type? | Yes in six lung tumours (prior AUROC 0.90 against 0.41) |

## Data

All public. Xenium breast Rep1/Rep2 and GSM7780155 (10x Genomics, Janesick et al.), GSE311609
(breast and lung), GSE350571, GSE348499, GSE193460; the in-vitro series GSE304137, GSE70884,
GSE180941, GSE331483, GSE51221 and GSE154646; CytoSig, GenePT embeddings, Open Targets and DepMap.
Exact accessions and versions are in the manuscript's data availability statement.
