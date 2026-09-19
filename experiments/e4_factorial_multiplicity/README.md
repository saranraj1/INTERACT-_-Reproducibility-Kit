# Experiment E4: 2x2 Factorial Intervention on Sample Multiplicity and Optimizer Exposure

## Purpose
Experiment E4 investigates whether increasing empirical sample-pool size within the finite transition support and/or increasing optimizer-step exposure materially reduces the observed ~23 percentage point spatial-transfer deficit.

## Experimental Design
A 2x2 full-factorial design evaluated across Seeds 42, 123, and 456:
- **Factor 1 (Sample Multiplicity, $N$):** $N = 2,500$ vs. $N = 10,000$ unique transition tuple presentations.
- **Factor 2 (Optimizer Exposure, $S$):** $S = 1,000$ steps ($25$ epochs) vs. $S = 4,000$ steps ($100$ epochs).

## Empirical Results
| Condition | Multiplicity ($N$) | Steps ($S$) | Epochs | Held-Out Accuracy ($\\text{Acc}_{\\text{heldout}}$) | Train Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C1 (Baseline)** | 2,500 | 1,000 | 25 | $75.03\\% \\pm 1.05\\%$ | $>95\\%$ |
| **C2 (Extended Steps)** | 2,500 | 4,000 | 100 | $76.24\\% \\pm 1.18\\%$ | $>95\\%$ |
| **C3 (High Multiplicity)**| 10,000 | 1,000 | 25 | $76.89\\% \\pm 0.92\\%$ | $>95\\%$ |
| **C4 (Joint Exposure)** | 10,000 | 4,000 | 100 | $77.81\\% \\pm 1.48\\%$ | $>95\\%$ |

## Running Experiment E4
```bash
python experiments/e4_factorial_multiplicity/run_e4_pipeline.py
```
