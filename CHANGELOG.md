# Release Changelog

## [1.2.0] - 2026-12-17

### Cross-Domain Extension (Experiment E6) & Full Reproducibility Kit
- **New Environments Beyond $10 \times 10$ GridWorld:**
  - `src/data/continuous_arena.py`: `16x16` Continuous Gaussian-Blob Visual Arena (`sigma=0.65`, continuous `+-0.20` sub-pixel jitter, contiguous `6x6` central quadrant holdout `[5..10]^2`, `256` base states).
  - `src/data/arithmetic.py`: 1D perceptual `OTIB-Arithmetic` (`[0..99]`, `sigma=0.75`, `+-0.20` jitter, contiguous `[40..59]` holdout, coprime `{+1, -1, +4, -4}`).
  - `src/models/domain_vaes.py`: `ArenaStateVAE`, `ArithmeticStateVAE`, `EquivLinearArithmeticVAE` compatible with unmodified `NeuralTheorizer`.
- **Experiment E6 (`scripts/run_extended_domains_suite.py`, `results/e6_extended_domains/`):**
  - Confirmed 3-step rollout drift discovery and recovery on `16x16` Arena (`100.00%` Stage 1, `99.94%` 3-step rollout, `81.50% ± 6.36%` Staged Comp OOD vs `4.72%` Std Joint and `9.67%` Equiv Joint).
  - Demonstrated dead-zone receptive-field barrier (`5.42%` equiv-MLP) and collinear Gumbel-STE collapse (`30.78%` amortized Stage-2) alongside `100.00%` `EquivLinear` Stage-1 and `95.67% ± 2.18%` `NEO-S` Comp OOD on `OTIB-Arithmetic`.
- **Standalone Reproducibility Kit:** Added `reproduce_all.py`, `.github/workflows/ci.yml`, pinned `pyproject.toml`/`requirements.txt`, SHA-256 summary checks, cleaned `__pycache__`/`.pyc` artifacts, fixed hardcoded paths across `E3`/`E4`/`E5`/`E6`, updated `manuscript/` to Figures 1–8 and Tables 1–7 + 4B (removed stale pre-remediation v1.0.0 PDF).

## [1.1.0] - 2026-12-16

### Closed-Loop Recovery (Experiment E5) & Forensic Remediation
- Patched baseline defects `F-01` (MDL scoring), `F-02` (VQ commitment gradient), `F-07` (log-space CE), and `F-08` (isolated RNG seeding); verified legacy `2.44% -> 4.28%` repaired V2 baseline.
- Added `run_e4_confirmation_suite.py` ($N=10$ seeds, log-CE check, strict target-disjoint holdout, 2D shift control) and Experiment E5 (`S3A = 93.94% ± 9.64%`, `S3 = 98.56% ± 0.69%` Comp OOD).

## [1.0.0] - 2026-09-19

### Initial Public Release
- Pure PyTorch implementation of NEO on OTIB-GridWorld, RDG/RTEG diagnostics, E3/E4 pipelines, frozen checkpoints, and initial v1.0 manuscript files.
