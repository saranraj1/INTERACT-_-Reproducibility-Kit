# Complete Reproduction Guide (INTERACT v1.2.0)

This guide enables independent researchers to verify every artifact checksum, run the automated test suite, inspect deterministic asset generation, and re-run **all** experiments (`E1`–`E6`) from raw training to final LaTeX tables and figures.

---

## 1. Environment Setup

- **Python:** `3.11` (verified on `3.11.5`)
- **Hardware:**
  - Verification, tests, baseline benchmarks, E3/E4, E5, and `OTIB-Arithmetic` run cleanly on CPU (`torch` CPU threads outperform GTX 1650 for small 56k-param MLPs).
  - `16x16` Continuous Arena (`E6`) runs ~3x faster on an NVIDIA GPU (`--device cuda`, ~16–23 min per seed on GTX 1650 vs. ~50–60 min per seed on CPU).

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# Optional CPU-only PyTorch wheel (faster CI/laptop setup):
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 2. Fast Verification (~45 seconds on CPU)

Run the full integrity, lint, unit/integration test, smoke, figure/table generation, and automated claim-matching check in one command:

```bash
python reproduce_all.py --mode verify
```

Or run the individual checks manually:
```bash
python -m ruff check src tests reproduce_all.py scripts/generate_manuscript_assets.py scripts/verify_paper_claims.py scripts/run_equivariant_closure_suite.py scripts/run_extended_domains_suite.py
python -m pytest -q
python scripts/run_smoke_test.py
python scripts/generate_manuscript_assets.py
python scripts/verify_paper_claims.py
```

To verify end-to-end E6 training in a throwaway temp folder (~10s):
```bash
python reproduce_all.py --mode quick
```

---

## 3. Step-by-Step Full Experimental Reproduction (`E1`–`E6`)

### 3.1 Baseline Repaired & Legacy Reproduction (`E1`–`E2`)
Run repaired 3-seed OTIB-GridWorld ($\alpha = 0.33$):
```bash
python reproduce_all.py --mode e1
```

### 3.2 Experiment E3: Frozen Stage-1 Grounding Gate Check
```bash
python reproduce_all.py --mode e3
```
*Expected outcome:* Stage-1 held-out cardinal accuracy plateaus around `~75%` (`100%` null), failing the pre-registered `>= 98.0%` Stage-1 gate.

### 3.3 Experiment E4 & Reviewer-Immunity Confirmation Suite
Run the $2 \times 2$ factorial intervention (`C1`–`C4`) and extended 10-seed + log-space + strict-holdout + equivariant positive-control suite:
```bash
python reproduce_all.py --mode e4
python reproduce_all.py --mode e4-confirm
```

### 3.4 Experiment E5: Closed-Loop Equivariant GridWorld Recovery (`E5-A`, `E5-B`, `S0`–`S3A`)
Trains equivariant CNN (`E5-A`) and linear (`E5-B`) VAEs strictly on `train_cells` transitions, confirms real 56,736-param FiLM-MLP Stage-1 gate passage (`99.17%`), and compares joint vs. staged $N=10{,}000$ OTIB transfer across Seeds `{42, 123, 456}`:
```bash
python reproduce_all.py --mode e5
```
*Estimated runtime:* ~18–25 min on multi-core CPU (`~6–8 min/seed`).

### 3.5 Experiment E6: Cross-Domain Generalization (`16x16` Continuous Arena & `OTIB-Arithmetic`)
Executes both extended domains across Seeds `{42, 123, 456}` with zero held-out coordinate leakage:
```bash
# Run both domains sequentially (recommended: CPU for arithmetic, CUDA for arena if available)
python reproduce_all.py --mode e6 --device auto
```
Or run per-domain / per-seed with automatic incremental caching under `results/e6_extended_domains/`:
```bash
python -u scripts/run_extended_domains_suite.py --domains arithmetic --seeds 42 123 456 --device cpu
python -u scripts/run_extended_domains_suite.py --domains arena --seeds 42 --device cuda
python -u scripts/run_extended_domains_suite.py --domains arena --seeds 123 --device cuda
python -u scripts/run_extended_domains_suite.py --domains arena --seeds 456 --device cuda
```

---

## 4. Compiling the Updated v1.2.0 Manuscript PDF

No TeX binary is bundled in Python dependencies. To compile `manuscript/interact_manuscript.tex` (with updated **Figures 1–8** and **Tables 1–7 + 4B**) on any TeX Live / MiKTeX / Overleaf environment:

```bash
cd manuscript
tectonic interact_manuscript.tex
# or standard LaTeX + BibTeX:
# pdflatex interact_manuscript && bibtex interact_manuscript && pdflatex interact_manuscript && pdflatex interact_manuscript
```
