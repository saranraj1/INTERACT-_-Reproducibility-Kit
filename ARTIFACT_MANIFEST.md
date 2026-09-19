# Research Artifact & File Manifest

| Path | Category | Description | Size | Status |
| :--- | :--- | :--- | :---: | :---: |
| `src/models/` | Source Code | StateVAE, FiLM-MLP executor, Codebook, and NEO models | ~150 KB | Available |
| `src/data/` | Source Code | OTIB-GridWorld environment, transition samplers, and splits | ~45 KB | Available |
| `src/training/` | Source Code | Multi-task loss functions, MDL selection, and trainers | ~85 KB | Available |
| `src/evaluation/` | Source Code | Self-Explainability, Transferability, and Primitiveness metrics | ~60 KB | Available |
| `scripts/` | Tooling | Autonomous execution scripts, table generators, and smoke tests | ~120 KB | Available |
| `configs/` | Configuration | Benchmark configuration YAMLs ($\alpha \in \{0.33, 0.66, 1.00\}$) | ~15 KB | Available |
| `checkpoints/state_vae_alpha033_seed42.pt` | Checkpoint | Frozen pre-trained StateVAE encoder/decoder (Seed 42) | 2.06 MB | Included |
| `checkpoints/state_vae_alpha033_seed123.pt` | Checkpoint | Frozen pre-trained StateVAE encoder/decoder (Seed 123) | 2.06 MB | Included |
| `checkpoints/state_vae_alpha033_seed456.pt` | Checkpoint | Frozen pre-trained StateVAE encoder/decoder (Seed 456) | 2.06 MB | Included |
| `checkpoints/neo_alpha033_seed42.pt` | Checkpoint | Pre-trained NEO model checkpoint (Seed 42) | 2.53 MB | Included |
| `checkpoints/neo_alpha033_seed123.pt` | Checkpoint | Pre-trained NEO model checkpoint (Seed 123) | 2.53 MB | Included |
| `checkpoints/neo_alpha033_seed456.pt` | Checkpoint | Pre-trained NEO model checkpoint (Seed 456) | 2.53 MB | Included |
| `checkpoints/checkpoints_manifest.json` | Metadata | Checkpoint metadata, hashes, and parameter accounting | 2.95 KB | Included |
| `experiments/e3_spatial_grounding/` | Experiment | E3 pipeline runner, results, and gate logs | ~250 KB | Included |
| `experiments/e4_factorial_multiplicity/`| Experiment | E4 factorial pipeline runner, preregistration, and results | ~350 KB | Included |
| `results/summaries/` | Results | Structured JSON results for NEO, E3, and E4 benchmarks | ~500 KB | Included |
| `manuscript/interact_manuscript.tex` | Publication | Master LaTeX source for the manuscript | 23.2 KB | Included |
| `manuscript/interact_manuscript.pdf` | Publication | Verified 12-page compiled manuscript PDF | 309 KB | Included |
| `manuscript/figures/` | Publication | Figures 1 through 6 in vector PDF and raster PNG formats | ~2.6 MB | Included |
| `manuscript/tables/` | Publication | Modular LaTeX table files (Tables 1 through 5) | ~16 KB | Included |
| `tests/` | Quality Assurance | Automated test suite (40 unit and component tests) | ~50 KB | Included |
