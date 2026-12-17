# INTERACT v1.2.0 — Reproducibility & Research Artifact Kit

**Paper Title:** *Causal Isolation and Recovery of Compositional Spatial Grounding in a Continuous-Latent World Model*  
**Author:** Saran Raj U (`saran17102005@gmail.com`)  
**Affiliation:** Department of Artificial Intelligence and Data Science, Chettinad College of Engineering and Technology, Karur, Tamil Nadu, India

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python: 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](pyproject.toml)
[![PyTorch: 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-orange.svg)](requirements.txt)
[![Release: v1.2.0](https://img.shields.io/badge/Release-v1.2.0-teal.svg)](CHANGELOG.md)

This repository is the standalone **v1.2.0 reproducibility kit** for **INTERACT**, containing all verified source modules, frozen baseline/E3/E4 checkpoints, full multi-seed E4-confirmation, E5 equivariant closure, and E6 cross-domain (`16x16` Continuous Arena + `OTIB-Arithmetic`) runners, serialized empirical JSONs with SHA-256 checksums, deterministic `pytest` tests (`59` checks), programmatic manuscript figure/table generators, and automated claim verification.

---

## Quickstart (1-Command Verification in ~45s)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python reproduce_all.py --mode verify
```

`reproduce_all.py --mode verify` automatically:
1. Verifies SHA-256 integrity of frozen `checkpoints/state_vae_alpha033_seed{42,123,456}.pt`, preserved `src/models/networks.py`, and summary `.sha256` manifests.
2. Runs `ruff` static lint checks (`src/`, `tests/`, scripts, and undefined-name `F821` sweep across all pipelines).
3. Runs all **59 `pytest` unit and integration tests**.
4. Executes the 10-phase PyTorch smoke test (`scripts/run_smoke_test.py`).
5. Regenerates all **Figures 1–8** (`.pdf` + `.png`) and **Tables 1–7 + 4B** (`manuscript/`) deterministically from `results/` and `experiments/`.
6. Runs `scripts/verify_paper_claims.py` to assert zero mismatch between empirical JSON statistics, parameter counts (`56,736` Executor; `55,430` Programmer; `96` Codebook), LaTeX cross-references, citations, and figures/tables.

To also run a tiny isolated end-to-end training check across both new domains (`E6` Arena + `OTIB-Arithmetic`) in a temporary directory without altering `results/`:

```bash
python reproduce_all.py --mode quick
```

---

## Full Experimental Scope & Verified Summary (`E1`–`E6`)

| Experiment / Stage | Setting / Domain | Key Verified Metric (Mean ± SD, `ddof=1`) | Runner / Summary |
| :--- | :--- | :--- | :--- |
| **Baseline & Forensics (`E1`–`E2`)** | $10 \times 10$ GridWorld ($\alpha=0.33$, 3 seeds) | Legacy `2.44% ± 0.52%` $\to$ Repaired V2 `4.28% ± 0.63%` Comp OOD; RDG C2 `M4 = 6.44% ± 2.78%` | `scripts/run_multi_seed.py` / `results/repaired_baseline_v2/` |
| **Experiment `E3` (Stage-1 Gate)** | Frozen CNN `StateVAE`, $56{,}736$-param FiLM-MLP | `75.03% ± 8.90%` held-out cardinal (`100.0%` null), fails `98.0%` gate | `experiments/e3_spatial_grounding/run_e3_v3_1_pipeline.py` |
| **Experiment `E4` & Confirmation** | $2 \times 2$ Factorial ($N \in \{2.5\text{k}, 10\text{k}\}$, $S \in \{1\text{k}, 4\text{k}\}$), $N=10$ seeds | `N=10` C4 `54.97% ± 30.40%`; Equiv. 2D Shift Control **`100.00% ± 0.00%`** | `experiments/e4_factorial_multiplicity/run_e4_confirmation_suite.py` |
| **Experiment `E5` (GridWorld Closure)** | Learned Equiv-CNN (`E5-A`) & Equiv-Linear (`E5-B`), $N=10\text{k}$ | Stage 1 **`99.17% ± 0.72%`**; Staged Comp OOD **`93.94% ± 9.64%`** (`S3A`), **`98.56% ± 0.69%`** (`S3`) vs. `34.11%` joint | `scripts/run_equivariant_closure_suite.py` / `results/e5_equivariant_closure/` |
| **Experiment `E6` (16x16 Arena)** | Continuous Gaussian blobs ($\sigma=0.65$, $\pm 0.20$ jitter, $[5..10]^2$ holdout) | Stage 1 **`100.00%`** (`99.94%` 3-step rollout); Staged Comp OOD **`81.50% ± 6.36%`** vs. `4.72%` Std Joint, `9.67%` Equiv Joint | `scripts/run_extended_domains_suite.py` / `results/e6_extended_domains/` |
| **Experiment `E6` (`OTIB-Arithmetic`)** | `[0..99]`, ops `{+1,-1,+4,-4}`, `[40..59]` band holdout | `Equiv-Reg MLP` Stage 1 `5.42%` (dead-zone RF failure); `EquivLinear` **`100.00%`** Stage 1, **`95.67% ± 2.18%`** `NEO-S` Comp OOD (Amortized STE `30.78%`) | `scripts/run_extended_domains_suite.py` / `results/e6_extended_domains/` |

---

## Repository Structure

```text
interact-world-model/
├── reproduce_all.py                  # Master CLI: verify | quick | e1 | e3 | e4 | e4-confirm | e5 | e6 | assets | all
├── pyproject.toml / requirements.txt # Exact runtime dependencies (Python 3.11, PyTorch 2.5.1)
├── REPRODUCE / REPRODUCTION.md       # Complete step-by-step reproduction manual
├── ARTIFACT_MANIFEST.md              # Full inventory & SHA-256 verification summary
├── CHANGELOG.md / CITATION.cff       # Release history & BibTeX/CFF citation metadata
├── .github/workflows/ci.yml          # Automated CI verification workflow
├── configs/                          # YAML configs (alpha 0.33 / 0.66 / 1.00 / smoke)
├── src/                              # Audited PyTorch modules (models, data, training, evaluation, utils)
├── tests/                            # 59 deterministic unit & integration tests (pytest)
├── scripts/                          # Benchmark, E5, E6, asset generation, and claim audit scripts
├── experiments/                      # E3, E4, and E4-confirmation runners & frozen artifacts
├── checkpoints/                      # Frozen StateVAE, NEO, and C0 baseline checkpoints + manifest
├── results/                          # Serialized multi-seed JSON summaries & .sha256 digests (E1-E6)
└── manuscript/                       # Canonical LaTeX source, Figures 1-8 (.pdf/.png), Tables 1-7 + 4B
```

See [REPRODUCTION.md](REPRODUCTION.md) for compute budgets, GPU vs. CPU guidance, and LaTeX compilation instructions.
