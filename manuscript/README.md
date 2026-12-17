# INTERACT Manuscript Source Package (v1.2.0)

**Paper Title:** Causal Isolation and Recovery of Compositional Spatial Grounding in a Continuous-Latent World Model  
**Author:** Saran Raj U (`saran17102005@gmail.com`)

## Contents
- `interact_manuscript.tex` — Complete LaTeX manuscript covering Forensics (`E1`–`E2`), Stage-1 Isolation (`E3`–`E4` + Confirmation), Closed-Loop Equivariant Recovery (`E5`), and Cross-Domain Generalization (`E6`).
- `references.bib` — 9 BibTeX entries (all cited & verified).
- `figures/` — Figures 1–8 (`figure1_pipeline` through `figure8_equivariant_domains`) in vector PDF and 300-DPI PNG.
- `tables/` — Tables 1–7 + 4B (`table1_neo_forensics.tex` through `table7_extended_domains.tex`).

## Regeneration & Compilation
Regenerate all figures and tables deterministically from serialized JSON results and verify every claim against source code:
```bash
python scripts/generate_manuscript_assets.py
python scripts/verify_paper_claims.py
```

Compile PDF externally using Tectonic or TeX Live (`pdflatex` + `bibtex`):
```bash
tectonic interact_manuscript.tex
```
*(Note: The superseded v1.0.0 PDF was intentionally removed so the source directory never ships an outdated binary; compile from the updated `.tex` above.)*
