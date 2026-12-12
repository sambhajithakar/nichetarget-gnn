# Wet-lab validation proposal for a collaborator: are spatial "niche-induced" TNBC targets real?

Prepared 12 Dec 2026 from the TransNiche analysis (44 TNBC patients, GSE348499; results in RESULTS_TRANSNICHE.md).
Purpose: a short, low-cost study that a breast cancer cell-biology lab can run in 3–4 months.

## The question the computation cannot answer

In 22 held-out TNBC patients, the niche effects that replicate across patients are almost all in genes that the
neighbouring macrophages, T cells or fibroblasts express more than the tumour cells do. Two explanations fit the data:

1. **Real induction.** Tumour cells switch these genes on when they sit next to these cells (for example interferon
   genes next to T cells).
2. **Measurement artefact.** Transcripts from the neighbouring cells are assigned to tumour cells by imaging
   segmentation (spillover).

Only an experiment in which tumour cells are measured on their own can separate the two.

## Stage 1 (decisive, about 6–8 weeks): transwell co-culture without cell contact

- **Tumour cells:** four TNBC lines that differ in subtype: MDA-MB-231, BT-549 (mesenchymal-like), HCC1806 and
  MDA-MB-468 (basal-like).
- **Niche partners, in 0.4 µm transwell inserts (no contact, no spillover possible):**
  (a) macrophages (THP-1 cells differentiated with PMA, or monocyte-derived with M-CSF);
  (b) activated T cells (anti-CD3/CD28), with recombinant IFN-γ as positive control;
  (c) fibroblasts (a primary or immortalised cancer-associated fibroblast line, with TGF-β1 as a control).
  Monoculture is the reference. 48 h and 96 h, three biological replicates.
- **Read-out:** RT-qPCR on the tumour cells only (cells in the lower well).
  - Myeloid-axis candidates: CD44, PLAUR, MSN, CTSL, GRN, NFKB2, HIF1A, IL13RA1
  - T-cell-axis candidates: STAT1, GBP1, IRF1, TAP1, CXCR4, PTPN1
  - Fibroblast-axis candidates: MMP14, FSTL1, THBS1, ITGB5
  - Negative-control genes with tumour-specific expression and no reproducible niche effect: CDH3, GABRP
  - Housekeeping: two reference genes (for example RPLP0, TBP)
- **Decision rule (fixed before the experiment):** a candidate counts as "induced" if it rises at least 1.5-fold over
  monoculture (FDR < 0.1) in at least 2 of the 4 lines with the matching partner. Candidates that are not induced are
  treated as likely spillover.
- **Optional contact arm:** direct co-culture with GFP-labelled tumour cells, then FACS-sorting the GFP+ cells before
  qPCR. This tests contact-dependent induction while still keeping the tumour signal pure.

## Stage 2 (only for genes confirmed in Stage 1, about 6–8 weeks): does blocking them matter in the niche?

- siRNA or CRISPRi knock-down in tumour cells, or a tool compound, compared between co-culture and monoculture.
  Read-outs: growth (live-cell imaging), 3D spheroid invasion, and chemotherapy sensitivity (paclitaxel).
- Example tool compounds for tractable candidates. Check availability and selectivity before ordering:
  CXCR4: plerixafor (AMD3100, approved for stem-cell mobilisation); αv integrins (ITGB5): cilengitide;
  PTPN1/2: an investigational dual inhibitor; HIF-1α: PX-478; MMP14: a blocking antibody (research grade);
  uPAR (PLAUR) and CD44: blocking antibodies (research grade).
- Success means the effect of blocking the gene is larger in co-culture than in monoculture. This is the
  niche-specific dependency that DepMap monoculture screens cannot show. In our data, these genes are not DepMap
  dependencies in 22 TNBC lines.

## Stage 3 (optional, tissue): protein in tumour cells next to the niche

Dual immunohistochemistry or immunofluorescence on archival TNBC sections (10–20 cases), for example PLAUR or CD44
with CD68, CXCR4 or STAT1 with CD3, and MMP14 with FAP. Membrane or nuclear protein is quantified in pan-CK+ tumour
cells as a function of distance to the partner cells. Protein staining of tumour-cell compartments is much less
affected by segmentation spillover than transcript assignment.

## What the collaborator gets and what we provide

- From us: the candidate list with cross-patient transferability scores, primer list, a pre-registered analysis plan,
  and all computational analyses (open code and data: GitHub sambhajithakar/nichetarget-gnn, branch novelty-ai).
- Co-authorship on the validation paper. Estimated consumables for Stage 1: cell lines, transwells, qPCR for about
  20 genes × 4 lines × 3 partners × 2 times × 3 replicates.

## Why this matters

If most "reproducible" spatial niche targets turn out to be spillover, that is a clear warning for spatial target
discovery. If some are truly induced, they are niche-specific TNBC vulnerabilities with cross-patient support. Either
outcome is publishable.
