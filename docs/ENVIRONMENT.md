# Reproduction Environment Specification

## System & Hardware Profile
* **Host Operating System:** Windows 11 Enterprise (build 10.0.26200, SP0)
* **Architecture:** x86_64 (AMD64)
* **CPU Model:** AMD / Intel multi-core processor with 12 logical cores
* **System Memory (RAM):** 7.34 GB Total (Available ~2.5 GB)
* **GPU / Accelerator:** None (`torch.cuda.is_available() == False`, CPU-only mode)

## Software & Toolchain
* **Python Runtime:** Python 3.11.5 (tags/v3.11.5:cce6ba9, Aug 24 2023, 14:38:34) [MSC v.1936 64 bit (AMD64)]
* **Core Machine Learning Library:** PyTorch 2.12.0+cpu
* **Numerical & Data Libraries:**
  * NumPy: >= 1.24
  * PyYAML: installed
  * Matplotlib: installed
* **Shell Environment:** PowerShell on Windows 11

## Primary Source Documents
* **Paper Title:** *Learning to Theorize the World from Observation*
* **Authors:** Doojin Baek\*, Gyubin Lee\*, Junyeob Baek, Hosung Lee, Sungjin Ahn (\* equal contribution)
* **Affiliation:** Machine Learning and Mind Lab (MLML), KAIST
* **Conference:** 43rd International Conference on Machine Learning (ICML 2026), Oral Presentation
* **ArXiv ID:** `2605.03413` (version: `v2`, June 2026)
* **OpenReview ID:** `wsA8LgHU5U`
* **Official Project Page:** `https://doojinbaek.github.io/publications/learning-to-theorize-the-world/`
* **Official Repository Status:** Exhaustively searched `ahn-ml` and author GitHub repositories; verified that no public repository or code release has been published.
* **Reproduction Source Basis:** Full TeX source (`main_arxiv.tex`), Algorithm 1 (Training), Algorithm 2 (Greedy Inference), Algorithm 3 (Test-Time Scaling), and Appendix C & F hyperparameter tables.

## Reproducibility Seed Management
* **Deterministic Seeds Used:** 42, 123, 456
* **Random Seed Controls:** `torch.manual_seed()`, `np.random.seed()`, `random.seed()`
