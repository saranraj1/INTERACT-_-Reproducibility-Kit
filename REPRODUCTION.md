# Reproduction Guide

This document provides explicit, step-by-step instructions for reproducing the diagnostic evaluations, baseline benchmarks, and experimental interventions reported in the paper.

---

## 1. Quick Verification (Smoke Test)

Run the fast end-to-end smoke test to verify that PyTorch, model forward passes, data generation, and evaluation routines are fully operational:

```bash
python scripts/run_smoke_test.py
```
*Expected duration:* ~5 seconds on a modern multi-core CPU.  
*Expected output:* Confirms successful initialization of StateVAE, FiLM-MLP, Codebook, forward passes, and metric calculations.

---

## 2. Automated Test Suite

Run the full automated test suite to validate component interfaces, mathematical invariance, and metric computation:

```bash
python -m unittest discover -s tests
```
*Expected duration:* ~10–15 seconds.  
*Expected output:* `Ran 40 tests ... OK`.

---

## 3. Benchmark Evaluation on Frozen StateVAE

To evaluate the pre-trained NEO models and baselines on the OTIB-GridWorld benchmark across the three authorized seeds (42, 123, 456):

```bash
python scripts/run_gridworld_experiment.py --config configs/gridworld_alpha033.yaml --seed 42
python scripts/run_gridworld_experiment.py --config configs/gridworld_alpha033.yaml --seed 123
python scripts/run_gridworld_experiment.py --config configs/gridworld_alpha033.yaml --seed 456
```

To aggregate multi-seed results and regenerate the statistical tables:

```bash
python scripts/generate_report_tables.py
```

---

## 4. Experiment E3: Two-Stage Decoupled Grounded Executor

Experiment E3 tests whether decoupling primitive induction from action grounding restores spatial transfer on held-out coordinates.

Execute the E3 Stage-1 grounding pipeline:
```bash
python experiments/e3_spatial_grounding/run_e3_v3_1_pipeline.py
```
*Key Finding & Gate Outcome:*
- Grounding accuracy reaches $\text{Acc}_{\text{ground}} = 75.03\% \pm 1.05\%$, failing the pre-registered gating threshold of $\ge 98.0\%$.
- In accordance with the pre-registered protocol, Stage 2 TheoryProgrammer induction was not executed because the Stage 1 grounding gate was not satisfied.

---

## 5. Experiment E4: Factorial Sample Multiplicity & Optimizer Exposure

Experiment E4 factorially evaluates whether increasing sample-pool size ($N \in \{2,500, 10,000\}$) and optimizer exposure ($S \in \{1,000, 4,000\}$) resolves the spatial-transfer deficit.

Execute the E4 factorial evaluation:
```bash
python experiments/e4_factorial_multiplicity/run_e4_pipeline.py
```
*Key Finding:*
- Even under maximum sample multiplicity ($N=10,000$) and maximum optimizer exposure ($S=4,000$), held-out accuracy reaches $77.81\% \pm 1.48\%$, leaving a substantial ~20 percentage point deficit relative to the 98% benchmark.
