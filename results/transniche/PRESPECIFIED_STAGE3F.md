# Stage 3f (pre-specified): are the fibroblast- and myeloid-niche genes inducible in tumour cells alone?

Written and pushed before the expression data of this stage were opened. Date: 2026-12-23.

## Question

Stage 3d showed that the replicated T/NK-niche genes are induced by IFN-gamma in tumour cells
measured without immune cells (11 of 11 lines). The two other axes were left open: the fibroblast
set failed in conditioned-medium data (9 breast lines, p = 0.50) and the myeloid set reached only
nominal significance in one sorted co-culture (Holm p = 0.076). Both tests were underpowered and
neither used the partner cells' canonical soluble mediator directly. Stage 3f repeats the stage-3d
design with the canonical cytokine of each partner lineage, in tumour cells cultured alone.

## Gene sets (fixed; identical to stage 3d)

Union of the top-50 (gene, niche) pairs of M2, M3 and M4 from the 22 training tumours, split by axis:
fibroblast 11 genes, myeloid 41, T/NK 16. Background: the remaining genes of the 991-gene universe.

## Data (chosen before any expression value was read)

* **E1, myeloid axis, TNF-alpha**: GSE51221, 17 human melanoma cell lines, 1000 U/ml TNF-alpha for
  72 h versus untreated, Illumina arrays, no immune cells present.
* **E2, fibroblast axis, TGF-beta1**: GSE203119 (MCF10A-M1, MCF10A-M2 and MDA-MB-231; TGF-beta 5 ng/ml
  versus the receptor inhibitor SB431542, 2, 8 and 24 h; RNA-seq TPM) and GSE154646 (SW480 and SW620
  colon lines, each in two constructs and two batches; TGF-beta1 versus DMSO; RSEM TPM). No
  fibroblasts are present in either.

## Processing

Arrays: log2 of the non-normalised signal, quantile normalisation across samples, probes collapsed to
genes by maximum mean intensity. RNA-seq: log2(TPM + 1). Induction is the per-gene log2 fold change,
treatment minus control, computed within each cell line (and, where applicable, within each construct,
batch and time point, then averaged over time points).

## Tests

* **H4a (primary, myeloid)**: in E1, the mean induction across the 17 lines is higher for the myeloid
  set than for the background (one-sided Mann-Whitney).
* **H4b (primary, fibroblast)**: in E2, the mean induction across all cell-line conditions is higher
  for the fibroblast set than for the background (one-sided Mann-Whitney), pooling the two series by
  averaging the per-condition induction of each gene.
* Holm adjustment over H4a and H4b. Supported if the adjusted p < 0.05.
* **Consistency (secondary)**: per cell line, whether the set median exceeds the background median;
  two-sided sign test.
* **Specificity (secondary, descriptive)**: the same statistic for all three axis sets under each
  stimulus, to see whether TNF-alpha and TGF-beta raise their own set more than the others. The
  interferon-stimulated genes shared between the T/NK and myeloid sets (GBP1, STAT1, IRF1, TAP1)
  are reported separately, because TNF-alpha induces them too.

## Reporting rule

Both results are reported whichever way they come out. A negative result for either axis leaves the
manuscript's current wording unchanged, which already says these two axes are open. No claim is
strengthened unless its own test passes.
