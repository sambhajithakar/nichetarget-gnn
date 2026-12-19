# Stage 3d results: induction in PURE tumour cells (plan PRESPECIFIED_PARACRINE.md, commit cfd9187, pushed before analysis)

Script scripts/transniche/paracrine.py; outputs in paracrine/. Gene sets: frozen stage-3 top-50 union per axis
(fibroblast 11, myeloid 41, T/NK 16 genes); background: the other genes of the 991-gene universe present in each dataset.
Induction is measured in tumour cells only, so partner-cell mRNA cannot contribute.

## Primary tests (Holm over the three)
| Dataset | Design | Axis tested | Set median (log2) | Background | p | Holm p | Rule |
|---|---|---|---|---|---|---|---|
| D1 GSE70884 | 9 breast cancer lines + CAF conditioned medium, 72 h, triplicate arrays | fibroblast | 0.007 | -0.000 | 0.50 | 0.50 | not supported |
| D2 GSE180941 | 11 cancer lines, IFN-γ 48 h vs 0 h, RNA-seq | T/NK | 0.95 | 0.012 | 6.1e-7 | 1.8e-6 | **supported** |
| D3 GSE331483 | MCF7 sorted CD45-negative after myeloid co-culture, 24 and 72 h | myeloid | 0.31 | 0.19 | 0.038 | 0.076 | not supported |

## D2, the positive result
The replicated T/NK niche genes are induced by IFN-γ in tumour cells with no immune cells present: median log2 fold
change 0.95 against 0.012 for the background, higher than background in 11 of 11 cell lines (sign test p = 0.001), and in
MDA-MB-231 alone median 1.06 (p = 5e-7). Strongest: GBP1 +4.9, WARS +4.4, IRF1 +4.1, STAT1 +3.3, MX1 +2.1 (log2).
Specificity: in the same data the fibroblast set was not induced (median -0.05, p = 0.93), while the myeloid set was
(p = 1.5e-4), which is expected because the myeloid top-50 contains interferon-response genes (STAT1, TAP1, GBP1, IFI16).
So the T/NK niche effect of stage 3 has an experimental, mixing-free explanation: T/NK-cell neighbours expose malignant
cells to IFN-γ and the same genes rise.

## D1 and D3, the negatives
Fibroblast conditioned medium produced almost no change in the fibroblast set (0.007 log2; higher than background in 5 of
9 lines). Descriptive observations, not primary: in CAF medium the myeloid set rose slightly (p = 0.002) and in
normal-fibroblast medium the fibroblast set rose nominally (0.049, p = 0.015, 7 of 9 lines). In the sorted myeloid
co-culture the myeloid set was above background at a nominal level only (0.31 vs 0.19, p = 0.038, Holm 0.076; top genes
TAP1 +1.5, CD44 +1.1, ZYX +1.0, STAT1 +0.9), and that dataset has one cell line and two timepoints, so it is weak either way.

## Reading
Of the three niche axes, only the T/NK axis is supported by an independent, mixing-free experiment, and there it is
supported strongly and consistently. For the fibroblast axis, paracrine induction of the replicated genes is not
detectable in nine breast cancer lines, which leaves spillover (stage 3c showed it is partly real) or contact-dependent
and matrix-dependent mechanisms that conditioned medium cannot reproduce. The myeloid axis remains undecided: its genes
overlap the interferon programme, and the only sorted co-culture available is a single luminal line.

Limits fixed in the plan: cell lines in conditioned medium are not tumours; D2 and D3 contribute one and one breast line;
IFN-γ treatment is not the same as a T cell next to a tumour cell; none of this makes the genes validated drug targets.

## Functional requirement (second question): gap, not a result
A public CRISPR screen of breast tumour cells co-cultured with fibroblasts, macrophages or T cells, with per-gene scores
in an openly accessible flat file, was searched for in GEO and not found (queries in the commit history; the T-cell
killing screens that exist are mouse, or publisher-hosted supplementary tables). Monoculture DepMap dependency was
already reported in stage 3 (the niche genes are depleted of dependencies). The functional claim therefore still needs
the transwell experiment plus a knockdown, as in COCULTURE_VALIDATION_PROTOCOL.md.
