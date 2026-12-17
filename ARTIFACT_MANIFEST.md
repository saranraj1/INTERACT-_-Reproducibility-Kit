# Research Artifact & File Manifest (v1.2.0)

| Path | Category | Description | Status |
| :--- | :--- | :--- | :--- |
| `reproduce_all.py` | Orchestrator | Unified CLI for verification, quick E2E check, and E1–E6 reproduction | Included |
| `pyproject.toml` / `requirements.txt` | Environment | Pinned Python 3.11 + PyTorch 2.5.1 runtime and ruff/pytest tooling | Included |
| `.github/workflows/ci.yml` | CI/CD | Automated Ubuntu verification workflow (`reproduce_all.py --mode verify`) | Included |
| `src/data/` | Source Code | `gridworld.py`, `continuous_arena.py` (`16x16`), `arithmetic.py` (`[0..99]`) | Included |
| `src/models/` | Source Code | `state_vae.py`, `domain_vaes.py`, `networks.py`, `codebook.py`, `neo.py`, `baselines.py` | Included |
| `src/training/` / `src/evaluation/` / `src/utils/` | Source Code | Repaired `losses.py`, `trainer.py`, `evaluator.py`, `metrics.py`, `seeding.py`, `paths.py` | Included |
| `tests/` | QA Suite | 59 deterministic unit & integration tests across 10 test modules | Included |
| `scripts/` | Runners & Audit | Smoke, baseline, E5 (`run_equivariant_closure_suite.py`), E6 (`run_extended_domains_suite.py`), `generate_manuscript_assets.py`, `verify_paper_claims.py` | Included |
| `experiments/` | Pre-Registered Suites | E3, E4, and E4-confirmation runners + frozen empirical logs/results | Included |
| `checkpoints/` | Frozen Weights | Legacy `state_vae_alpha033_seed{42,123,456}.pt`, `neo_alpha033_seed*.pt`, `rteg_c0/C0_seed*.pt`, manifest | Included |
| `results/` | Verified Empirical JSONs | Repaired V2, E4 Confirmation (`.sha256`), E5 Closure (`.sha256`), E6 Domains (`.sha256`), RDG, Forensics | Included |
| `manuscript/` | Publication Source | Updated `interact_manuscript.tex`, `references.bib`, Figures 1–8 (`.pdf`/`.png`), Tables 1–7 + 4B | Included |
