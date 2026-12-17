# Release Validation Report (INTERACT v1.2.0)

- **Repository Target:** `C:\Researches\INTERACT_GITHUB_RELEASE`
- **Release Tag:** `v1.2.0`
- **Python / PyTorch:** `3.11.5` / `2.5.1`

## Verified Guarantees
1. **Standalone Zero-Hardcoded-Path Execution:** All `reproduction.*`, `final_submission_validation/`, and local drive paths rewritten cleanly to resolve relative to repository root (`src/`, `tests/`, `scripts/`, `experiments/`, `checkpoints/`, `results/`, `manuscript/`).
2. **Cryptographic Integrity:** Verified SHA-256 checksums for frozen `state_vae_alpha033_seed{42,123,456}.pt`, untouched `src/models/networks.py` (`4f4caa...`), and summary manifests for E4 Confirmation, E5 Closure, and E6 Extended Domains.
3. **Code Quality & Tests:** `ruff check`, `F821` sweep, `59/59` `pytest` tests, `scripts/run_smoke_test.py`, `scripts/generate_manuscript_assets.py`, `scripts/verify_paper_claims.py`, and `reproduce_all.py --mode quick` executed cleanly inside `INTERACT_GITHUB_RELEASE`.
4. **TeX Compiler Note:** Local host lacks `tectonic`/`pdflatex`/`xelatex`; stale v1.0.0 `interact_manuscript.pdf` was removed, and `manuscript/interact_manuscript.tex` + Figures 1–8 + Tables 1–7 + 4B are verified ready for external LaTeX compilation.
