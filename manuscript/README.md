# INTERACT Manuscript Source Package

**Paper Title:** Empirical Evaluation of Spatial Grounding, Sample Multiplicity, and Optimizer Exposure in a Continuous-Latent World Model  
**Author:** Saran Raj U  
**Affiliation:** Department of Artificial Intelligence and Data Science, Chettinad College of Engineering and Technology, Karur, Tamil Nadu, India  
**Correspondence:** `saran17102005@gmail.com`  

---

## Package Contents & Directory Structure

```
submission_package/
├── README.md                  # This compilation and structure guide
├── interact_manuscript.tex    # Master LaTeX source document
├── references.bib             # Complete BibTeX bibliography (6 entries)
├── figures/                   # Figures 1–6 in vector PDF and raster PNG formats
│   ├── figure1_pipeline.pdf
│   ├── figure1_pipeline.png
│   ├── figure2_neo_forensics.pdf
│   ├── figure2_neo_forensics.png
│   ├── figure3_latent_geometry.pdf
│   ├── figure3_latent_geometry.png
│   ├── figure4_e3_grounding.pdf
│   ├── figure4_e3_grounding.png
│   ├── figure5_e4_factorial.pdf
│   ├── figure5_e4_factorial.png
│   ├── figure6_evidence_boundary.pdf
│   └── figure6_evidence_boundary.png
└── tables/                    # Modular LaTeX table environments (tabularx)
    ├── table1_neo_forensics.tex
    ├── table2_e3.tex
    ├── table3_e4_design.tex
    ├── table4_e4_results.tex
    └── table5_claim_boundary.tex
```

---

## Compilation Instructions

### Using Tectonic (Recommended, Self-Contained)
```bash
tectonic interact_manuscript.tex
```

### Using Standard XeLaTeX / BibTeX Toolchain
```bash
xelatex interact_manuscript
bibtex interact_manuscript
xelatex interact_manuscript
xelatex interact_manuscript
```

### Required LaTeX Packages
All required packages are standard in TeX Live, MiKTeX, and MacTeX distributions:
- `geometry`, `amsmath`, `amssymb`, `graphicx`, `booktabs`, `tabularx`, `array`, `hyperref`, `cite`, `microtype`, `xcolor`

---

## Artifact Scope & Classification

This archive is classified as a **Category A (Manuscript-Production Package)**. It contains all source files, tables, figures, and bibliographic entries required to build the complete 12-page manuscript PDF. Computational reproduction materials (trained model checkpoints, raw training logs, and dataset pipelines) are curated separately in the research program repository archive.
