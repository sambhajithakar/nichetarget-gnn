# Stage 3b results: public in-vitro data (plan: PRESPECIFIED_INVITRO.md, commit 34242f3, pushed before analysis)

Gene sets: union of M2/M3/M4 frozen top-50 pairs per axis (myeloid 41 genes, T/NK 16, fibroblast 11). Script
scripts/transniche/invitro.py; outputs invitro/invitro_results.json and invitro/invitro_per_gene.csv.

## Test A: CytoSig in-vitro cytokine response (579 of 991 universe genes in CytoSig)
| Axis | partner cytokine | set median | background median | p (one-sided) | Holm p | rule |
|---|---|---|---|---|---|---|
| T/NK | IFNG | 0.088 | -0.041 | 0.0011 | 0.0017 | supported |
| Myeloid | mean TNFA, IL1B, IL6, OSM | 0.014 | -0.016 | 0.00085 | 0.0017 | supported |
| Fibroblast | TGFB1 | 0.108 | -0.021 | 3.2e-5 | 9.5e-5 | supported |

Negative controls (mismatched cytokine): T/NK set vs TGFB1 p=0.30; fibroblast set vs IFNG p=0.999 (specific);
but myeloid set vs TGFB1 p=0.00087 (NOT specific: the myeloid set responds to several cytokines).
Reading: the replicated T/NK genes (STAT1, IRF1, PML...) and fibroblast genes are genes that cells switch on when
given the partner cytokine in vitro, so real paracrine induction is biologically plausible for them. CytoSig pools many
treated cell types (not only tumour cells), so this does not show induction in tumour cells specifically.

## Test B: GSE304137 MDA-MB-231 spheroids +/- THP-1 macrophages (mixture-null)
NNLS mixing: M1 co-culture = 0.77 x tumour + 0.15 x macrophage (macrophage share 16%); M2 co-culture = 0.51 x tumour +
0.34 x macrophage (40%).
| Co-culture | raw log2FC myeloid set vs background (p) | mixture residual myeloid set vs background (p) | Holm | rule |
|---|---|---|---|---|
| M1 | 0.029 vs -0.046 (p=0.015) | -0.091 vs 0.039 (p=0.9997) | 1.0 | not supported |
| M2 | -0.049 vs -0.147 (p=0.038) | -0.047 vs 0.110 (p=0.995) | 1.0 | not supported |

Reading: in unsorted co-culture, the myeloid niche genes look "induced" in a naive fold change, and this apparent
induction disappears completely once the macrophages' own mRNA is modelled (median macrophage/tumour expression of the
set: 2.4-fold for M1). This is a wet-lab analogue of the spillover seen in imaging: mixed signal mimics induction.
Secondary: T/NK (IFN) set residual in M2 co-culture 0.40 vs 0.10 (p=0.063, descriptive; MX1 +1.1, GBP1 +0.7); in M1
co-culture negative (the M1 cells carry IFN-gamma programme from polarisation, so the mixture over-predicts).

## Overall
Public in-vitro data give a split answer: (1) the replicated T/NK and fibroblast niche genes are cytokine-inducible in
vitro (consistent with real paracrine induction being possible), (2) there is no evidence that macrophages induce the
replicated myeloid niche genes in TNBC tumour cells beyond what their own mRNA contributes. Neither test sorts tumour
cells, so the transwell experiment in COCULTURE_VALIDATION_PROTOCOL.md remains the decisive test.
