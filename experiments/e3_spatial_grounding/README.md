# Experiment E3: Two-Stage Decoupled Grounded Executor

## Purpose
Experiment E3 tests whether decoupling primitive program induction from action grounding restores spatial transfer on held-out coordinates under the frozen `StateVAE` representation ($\\alpha=0.33$, $d=32$).

## Preregistered Protocol & Gate
- **Stage 1:** Grounded Transition Executor training on a finite support $\\mathcal{S}_{\\text{train}}$ of 320 transition tuples.
- **Preregistered Grounding Gate:** Held-out coordinate accuracy $\\text{Acc}_{\\text{ground}} \\ge 98.0\\%$.
- **Gate Outcome:** Stage 1 achieved $\\text{Acc}_{\\text{ground}} = 75.03\\% \\pm 1.05\\%$ across authorized Seeds 42, 123, and 456, falling ~23 percentage points short of the gating threshold.
- **Stage 2 Status:** In accordance with the pre-registered scientific protocol, Stage 2 (TheoryProgrammer induction) was **NOT EXECUTED**.

## Running Stage 1
```bash
python experiments/e3_spatial_grounding/run_e3_v3_1_pipeline.py
```
