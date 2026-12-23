# Worked example: niche-target rankings in six lung tumours

This runs the whole workflow end to end on public data in about ten minutes, with a download of
roughly 125 MB. It reproduces the lung analysis of stage 3g.

## 1. Install

```bash
git clone https://github.com/sambhajithakar/nichetarget-gnn
cd nichetarget-gnn
pip install -e .
transniche --help
```

The real-data workflow needs only numpy, scipy, pandas, h5py, pyarrow and scikit-learn. PyTorch is
needed only for the graph neural network of stages 1 and 2 (`pip install -e '.[gnn]'`).

## 2. Download six NSCLC tumours (GSE311609, Xenium Prime 5K)

```bash
mkdir -p lung && cd lung
for G in GSM9509134 GSM9509135 GSM9509136 GSM9509137 GSM9509138 GSM9509139; do
  base="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9509nnn/$G/suppl/"
  for f in $(curl -s "$base" | grep -oE "${G}_[A-Za-z0-9_]*(cell_feature_matrix\.h5|cells\.parquet\.gz)" | sort -u); do
    curl -O "$base$f"
  done
done
cd ..
```

Each tumour needs two files: `*cell_feature_matrix.h5` (the cell-by-gene counts) and
`*cells.parquet.gz` (the cell centroids). Any 10x Xenium output directory works the same way.

## 3. Per-tumour niche effects

```bash
transniche effects --data lung --out effects_lung
```

For every tumour this clusters the cells, assigns a lineage to each cluster from the fixed marker
sets, and fits, in malignant cells only, the regression of log-normalised expression on the
fractions of fibroblasts, myeloid cells, T/NK cells, B/plasma cells and endothelial cells among the
15 nearest cells, adjusted for library size and for a gene-specific spillover covariate, with
standard errors clustered over 200-micrometre tiles. One `.npz` and one `.json` per tumour:

```
effects_lung/GSM9509134.npz    beta, se (genes x 5 axes), gamma, mean_mal, det_mal, specificity
effects_lung/GSM9509134.json   cell counts per lineage, quality-gate inputs, run time
```

## 4. Build a cross-patient ranking

```bash
transniche rank --effects effects_lung --out rank_lung
```

Writes `pair_scores.csv.gz` (every gene x axis pair with its scores) and `ranking.json` with the top
50 pairs of each ranking: M2 fixed-effect meta-analysis, M3 predictive probability that the effect is
positive in a new patient, M5 expected probability that the pair replicates in a new patient.

## 5. Evaluate in held-out tumours

```bash
transniche evaluate --rank rank_lung --effects effects_heldout --out eval_lung
```

`replication_rate.csv` gives, for each held-out tumour, the share of each ranking's top 50 pairs that
are positive with one-sided p < 0.05 in that tumour, next to the chance rate of the same tumour.
`endpoints.json` adds one-sided Wilcoxon tests against the reference ranking (`--reference M2`).

**Use tumours that are not in `rank`.** Evaluating a ranking on the same tumours it was built from
returns an optimistic number; in the six lung tumours it gives 62 to 72% in sample against a chance
rate of 12%, while the honest leave-one-patient-out figure is 45%.

## What the numbers mean

A high replication rate says the ranking transfers between patients, not that the genes are good drug
targets: in the paper most of the pairs that replicate are genes expressed by neighbouring immune and
stromal cells, which can be real paracrine induction, segmentation spillover, or both. See
`results/transniche/RESULTS_*.md` for how far each explanation was tested.
