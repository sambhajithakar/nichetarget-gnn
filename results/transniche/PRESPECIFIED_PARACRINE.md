# Stage 3d: are the replicated niche genes induced in PURE tumour cells by neighbour-derived signals? (pre-specified)

Written 19 Dec 2026. Public datasets were searched by design and metadata only (GEO sample titles, growth protocols and
platforms); no expression values of any dataset below have been read. Committed and pushed before analysis.

## Why
Stage 3 found that the (gene, niche) effects that replicate across triple-negative tumours are almost all in genes
expressed more by the neighbouring non-malignant cells, which can mean transcript spillover or genuine paracrine
induction. Stage 3b showed that in an unsorted co-culture the apparent induction of the myeloid set was fully explained
by macrophage mRNA, and stage 3c showed that re-segmentation removes only a small part of the in-situ signal. The
decisive public test is therefore a design in which only tumour cells are measured: tumour cells exposed to the
neighbour's secretome and then profiled alone, or sorted away from the partner cells after co-culture. Mixing cannot
produce a signal in such data.

## Datasets (fixed now; chosen on design, not on results)
- D1, fibroblast axis: GSE70884. Nine breast cancer cell lines treated for 72 h with conditioned medium from
  breast cancer-associated fibroblasts (cmBCAF) or normal fibroblasts (cmNHDF) versus control medium, biological
  triplicates, Illumina HumanHT-12 V4 arrays (non-normalised file).
- D2, T/NK axis: GSE180941. Eleven cancer cell lines (including MDA-MB-231 and MCF7) profiled 0 h and 48 h after
  IFN-γ treatment, RNA-seq (TPM matrix). IFN-γ is the fixed partner cytokine of the T/NK axis (stage 3b).
- D3, myeloid axis: GSE331483. MCF7 cells co-cultured with human monocytic suppressive cells for 24 h or 72 h, or
  cultured alone, FACS-sorted on CD45-negativity before sequencing, three biological replicates.
If a file cannot be parsed or a dataset lacks the stated groups, that dataset is reported as unusable, with the reason.

## Gene sets and background
As in stage 3b: G_axis = genes in the union of the M2, M3 and M4 frozen top-50 pairs for that axis (fibroblast 11,
myeloid 41, T/NK 16 genes). Background = the other genes of the 991-gene stage-3 universe present in that dataset.

## Processing (fixed now)
D1: log2 of the non-normalised array intensities, quantile-normalised across samples, probes collapsed to genes by
maximum mean intensity; per cell line, induction = mean(conditioned medium) − mean(matched control); the cell line's
own controls are used where two control batches exist.
D2: induction = log2((TPM at 48 h + 1)/(TPM at 0 h + 1)) per cell line.
D3: counts to CPM, induction = log2((mean CPM co-culture + 1)/(mean CPM alone + 1)), 24 h and 72 h separately.
Each dataset's primary statistic is the median induction across its cell lines (D1, D2) or timepoints (D3) per gene.

## Endpoints
Primary (one per dataset, Holm over the three): one-sided Mann-Whitney that the matching axis set has higher induction
than the background. "Independent induction supported" for that axis if Holm p < 0.05 and the set median exceeds the
background median.
Secondary, all descriptive: (i) specificity, each dataset tested against the two non-matching axis sets; (ii) per-cell-line
consistency, number of cell lines in which the set median exceeds the background median, with a two-sided sign test;
(iii) restriction to the triple-negative lines of D1 and D2; (iv) restriction to malignant-specific genes (stage-3
definition); (v) the single most strongly induced genes of each set, named for the discussion.

## Interpretation fixed in advance
Support in these data shows that neighbour-derived signals can induce the replicated genes in tumour cells with no
partner-cell mRNA present; it does not show that this is what produces the in-situ niche effects, and it does not make
the genes validated drug targets. Failure would leave spillover as the leading explanation. Cell lines in serum-free or
conditioned medium are not tumours, the partner cells are cell-line or donor-derived, and D2 and D3 contribute one
breast line each, so the axes are not equally well covered. All results will be reported, whatever their direction.

## Functional requirement (second question, searched and reported, not promised)
Public co-culture or in-vivo CRISPR screens of breast tumour cells with fibroblasts, macrophages or T cells were
searched. If no screen covers the niche genes in a stroma-dependent setting, this is stated as a gap rather than
substituted with a monoculture screen (DepMap monoculture dependency was already reported in stage 3).
