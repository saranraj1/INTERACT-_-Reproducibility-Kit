# INTERACT: Empirical Evaluation of Spatial Grounding, Sample Multiplicity, and Optimizer Exposure in a Continuous-Latent World Model

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](requirements.txt)
[![PyTorch: 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](requirements.txt)
[![Status: Research Frozen](https://img.shields.io/badge/Status-Research%20Frozen-lightgrey.svg)](CHANGELOG.md)

This repository contains the complete experimental source code, frozen model checkpoints, diagnostic logs, and publication materials for the **INTERACT** research program.

---

## 1. Project Title & Overview
**Title:** *Empirical Evaluation of Spatial Grounding, Sample Multiplicity, and Optimizer Exposure in a Continuous-Latent World Model*  
**Author:** Saran Raj U  
**Affiliation:** Department of Artificial Intelligence and Data Science, Chettinad College of Engineering and Technology, Karur, Tamil Nadu, India  
**Correspondence:** `saran17102005@gmail.com`  

The INTERACT program investigates how continuous-latent world models (specifically the NEO architecture evaluated on GridWorld environments) represent spatial transitions, whether spatial operations extrapolate across coordinates, and whether held-out generalization deficits can be overcome through increased training sample multiplicity or extended optimizer exposure.

---

## 2. Research Motivation & Core Questions
Continuous-latent world models learn compressed state representations from observation and induce transition dynamics over latent manifolds. In benchmark GridWorld domains, prior work reported high in-distribution reconstruction and transition fitting. However, this raises critical questions:
1. **Translation Equivariance:** Do continuous latent encoders map identical spatial actions (e.g., "move right") across different spatial coordinates to consistent vector displacements?
2. **Spatial Grounding:** Does high transition accuracy on training coordinates translate to zero-shot generalization on held-out coordinates?
3. **Multiplicity vs. Representation Barrier:** Can increasing presentation density and optimizer exposure within a finite transition support resolve observed generalization deficits, or does the deficit reflect representational and architectural constraints?

---

## 3. Summary of the INTERACT Investigation
The research program executed a phased experimental pipeline:
1. **Independent NEO Reproduction & Forensic Audit:** Re-implemented and reproduced the NEO continuous-latent world model on $10 \times 10$ OTIB-GridWorld under authorized seeds 42, 123, and 456.
2. **Latent Geometry Characterization:** Audited the pre-trained `StateVAE` representation, uncovering severe departures from translation equivariance (mean pairwise cosine similarity of same-action displacements $\approx 0.00$) and substantial norm dispersion ($\text{CV}_{\text{norm}} \approx 0.33\text{--}0.41$).
3. **Diagnostic Controls (RDG & RTEG):** Evaluated relative displacement conditioning and translation-equivariant baselines.
4. **Experiment E3 (Two-Stage Decoupled Grounded Executor):** Tested whether decoupling primitive induction from grounding recovers spatial transfer.
5. **Experiment E4 (2x2 Factorial Intervention):** Factorially evaluated sample multiplicity ($N \in \{2,500, 10,000\}$) and optimizer exposure ($S \in \{1,000, 4,000\}$).

---

## 4. Main Experimental Components
- **NEO Reproduction:** Complete implementation of `StateVAE`, `Codebook`, `FiLM-MLP Executor`, and Minimum Description Length (`MDL`) hypothesis selection.
- **Diagnostic Controls (RDG & RTEG):** Controlled baselines isolating relative coordinate parameterization from continuous metric distortion.
- **Experiment E3:** Preregistered two-stage grounded executor intervention with a strict $\ge 98.0\%$ held-out accuracy gate.
- **Experiment E4:** Full-factorial evaluation separating sample presentation density from gradient step exposure.

---

## 5. Main Scientific Findings
1. **Local Fitting Coexists with Global Transfer Failure:** The FiLM-MLP executor fits training transitions with $>95\%$ accuracy, but consistently collapses to $\approx 75.03\% \pm 1.05\%$ accuracy on held-out coordinates.
2. **Latent Representation Non-Equivariance:** Cardinal action translations do not map to consistent vectors in `StateVAE` latent space. Same-action displacement vectors exhibit a mean pairwise cosine similarity of $\approx -0.0056$ and norm coefficients of variation between $0.33$ and $0.41$.
3. **E3 Stage 1 Gate Failure:** The grounding gate ($\\text{Acc}_{\\text{ground}} \\ge 98.0\\%$) failed at $75.03\\%$, precluding execution of Stage 2 TheoryProgrammer induction under the pre-registered protocol.
4. **E4 Factorial Disconfirmation:** Quadrupling sample multiplicity ($N=10,000$) and quadrupling optimizer exposure ($S=4,000$) only modestly increased accuracy from $75.03\\%$ to $77.81\\% \\pm 1.48\\%$, leaving an unresolved ~20 percentage point deficit relative to the 98% benchmark.

---

## 6. Experimental Limitations & Epistemic Claim Boundaries
- **Sample Size:** Evaluated on $N=3$ pre-registered seeds ({42, 123, 456}). Results support descriptive paired comparisons but preclude population-level claims.
- **Domain Scope:** Evaluated on a deterministic $10 \times 10$ GridWorld with clamped boundaries and a closed 320-transition support.
- **Fixed Substrate:** Evaluated specifically on pre-trained `StateVAE` ($\\alpha=0.33$) and a FiLM-MLP executor. Does not establish universal limits for all continuous world models or general neural architectures.
- **Causal Indeterminacy:** The experiments do not mathematically separate latent metric distortion from MLP inductive biases.
- **Unexecuted Stage 2:** Stage 2 TheoryProgrammer induction was explicitly not run due to the Stage 1 gate termination.

---

## 7. Repository Directory Structure
```
interact-world-model/
├── README.md                      # This primary documentation guide
├── LICENSE                        # MIT License
├── CITATION.cff                   # Citation metadata
├── requirements.txt               # Pinned Python package dependencies
├── pyproject.toml                 # Packaging configuration
├── REPRODUCTION.md                # Step-by-step reproduction walkthrough
├── ARTIFACT_MANIFEST.md           # Complete asset inventory and file accounting
├── CHANGELOG.md                   # Release history and wording updates
├── configs/                       # Pinned experiment configuration YAMLs
│   ├── gridworld_alpha033.yaml
│   ├── gridworld_alpha066.yaml
│   ├── gridworld_alpha100.yaml
│   └── gridworld_smoke.yaml
├── src/                           # Pure PyTorch source implementation
│   ├── data/                      # OTIB-GridWorld environment & transition samplers
│   ├── models/                    # StateVAE, FiLM-MLP, Codebook, and NEO models
│   ├── training/                  # Losses, MDL selection, and two-timescale trainer
│   ├── evaluation/                # Self-Ex, Transf, and Primitiveness metrics
│   ├── interact/                  # INTERACT-1 core interfaces
│   └── interact2/                 # INTERACT-2 theory induction & verification
├── scripts/                       # Executable runners & utilities
│   ├── run_smoke_test.py          # Fast end-to-end smoke test (~5s)
│   ├── run_gridworld_experiment.py# Full benchmark evaluation runner
│   ├── run_multi_seed.py          # Multi-seed evaluation runner
│   ├── run_neo_forensic_audit.py  # Forensic audit runner
│   └── generate_report_tables.py  # Report table generator from JSONs
├── experiments/                   # Modular experimental pipelines
│   ├── e3_spatial_grounding/      # E3 runner, specifications, and results
│   ├── e4_factorial_multiplicity/ # E4 runner, preregistration, and results
│   ├── rdg_control/               # RDG diagnostic control documentation
│   └── rteg_control/              # RTEG diagnostic control documentation
├── checkpoints/                   # Frozen model checkpoints & manifest (13.1 MB)
│   ├── checkpoints_manifest.json
│   ├── state_vae_alpha033_seed42.pt
│   ├── state_vae_alpha033_seed123.pt
│   ├── state_vae_alpha033_seed456.pt
│   ├── neo_alpha033_seed42.pt
│   ├── neo_alpha033_seed123.pt
│   └── neo_alpha033_seed456.pt
├── results/                       # Canonical frozen benchmark summaries & logs
├── manuscript/                    # Submission-validated paper source & PDF
│   ├── interact_manuscript.tex    # Master LaTeX source with corrected H_struct
│   ├── interact_manuscript.pdf    # Cleanly compiled 12-page manuscript PDF
│   ├── references.bib             # Complete BibTeX references
│   ├── figures/                   # Figures 1-6 (vector PDF + raster PNG)
│   └── tables/                    # Modular LaTeX table environments (1-5)
├── docs/                          # Scientific audit reports & specifications
│   ├── ENVIRONMENT.md             # Hardware and OS profiles
│   ├── REPRODUCTION_REPORT.md     # Full 17-section reproduction report
│   ├── EXPERIMENT_LOG.md          # Provenance logs
│   ├── PAPER_TO_CODE_MAP.md       # Conceptual mapping
│   └── RESULT_COMPARISON.md       # Paper vs reproduction comparisons
└── tests/                         # Automated test suite (40 tests)
```

---

## 8. Software Requirements
- **Python:** Version 3.10 or 3.11 (tested on 3.11.5).
- **Core ML Framework:** PyTorch $\\ge 2.0.0$ (`torch`, `torchvision`). CPU-only mode is fully supported.
- **Scientific Libraries:** NumPy $\\ge 1.24$, SciPy $\\ge 1.10$, scikit-learn $\\ge 1.2$.
- **Utilities:** PyYAML, Matplotlib, Seaborn, tqdm.
- **LaTeX (Optional, for building the paper):** Tectonic or XeLaTeX + BibTeX.

---

## 9. Installation Instructions

Clone the repository and install dependencies in a clean virtual environment:

```bash
git clone https://github.com/saranraj1/interact-world-model.git
cd interact-world-model

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 10. Dataset & Checkpoint Availability
- **Datasets:** The OTIB-GridWorld transition tuples and evaluation splits are generated deterministically using seed-pinned procedural generators (`src/data/gridworld.py`). No external download is required.
- **Checkpoints:** All 6 frozen model weights ($13.1$ MB total) are included directly in `checkpoints/`. Integrity hashes and parameter architectures are cataloged in `checkpoints/checkpoints_manifest.json`.

---

## 11. External Artifacts
No external hosting or Git LFS is required. All necessary code, configs, weights, and verification tests reside entirely within this self-contained repository.

---

## 12. Experiment Reproduction

### A. Quick Smoke Verification (~5 seconds)
```bash
python scripts/run_smoke_test.py
```

### B. Run Automated Tests (~10 seconds)
```bash
python -m unittest discover -s tests
```

### C. Run Full Multi-Seed Benchmark
```bash
python scripts/run_multi_seed.py --config configs/gridworld_alpha033.yaml
```

### D. Run Experiment E3 (Stage 1 Grounding Gate)
```bash
python experiments/e3_spatial_grounding/run_e3_v3_1_pipeline.py
```

### E. Run Experiment E4 (Factorial Multiplicity & Optimizer Exposure)
```bash
python experiments/e4_factorial_multiplicity/run_e4_pipeline.py
```

---

## 13. Running Evaluation & Diagnostics
To inspect latent geometry characteristics:
```bash
python scripts/run_neo_forensic_audit.py
```
To regenerate all LaTeX/Markdown tables from raw JSON records:
```bash
python scripts/generate_report_tables.py
```

---

## 14. Expected Outputs
- **Console:** Real-time logging of epoch loss, accuracy, and metric breakdowns.
- **JSON Results:** Output records are written to `results/summaries/` and `experiments/*/results/`.
- **Logs:** Verbose diagnostic execution traces are written to respective experiment subfolders.

---

## 15. Known Limitations & Troubleshooting
- **CPU vs GPU:** The experiments were calibrated and benchmarked on multi-core CPUs. Running on CUDA devices requires setting `device: "cuda"` in YAML configuration files.
- **Memory Footprint:** The entire pipeline executes comfortably within $< 4$ GB of system RAM.

---

## 16. Citation Information
If you use this codebase or the research artifacts, please cite:

```bibtex
@article{saranraj2026interact,
  title={Empirical Evaluation of Spatial Grounding, Sample Multiplicity, and Optimizer Exposure in a Continuous-Latent World Model},
  author={Saran Raj U},
  year={2026},
  url={https://github.com/saranraj1/interact-world-model}
}
```

---

## 17. License & Artifact Usage
This software and documentation are licensed under the [MIT License](LICENSE). Checkpoints and diagnostic logs are provided for non-commercial research reproduction and evaluation.

---

## 18. Research Status & Contact
- **Research Program Status:** **HALTED / FROZEN**. The empirical investigation is completed and all reported numbers are final. No further model training or architecture modifications are planned.
- **Contact:** Saran Raj U (`saran17102005@gmail.com`)
