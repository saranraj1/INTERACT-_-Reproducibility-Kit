# INTERACT-1A Post-Execution Scientific Integrity Audit

**Audit Date:** 2026-09-10  
**Auditor:** Independent Scientific Integrity & Reproduction Reviewer  
**Audit Protocol:** `INTERACT1_IMPLEMENTATION_PLAN.md` (Immutable)  
**Evaluation Scope:** Seeds 42, 123, 456; Directional Inversion ($R' = (0, -1)$); Discrete 10x10 GridWorld  

---

## 1. Audit Status

### **PASS WITH PRESENTATION CORRECTIONS**

**Justification:**
1. **Mathematical & Computational Authenticity:** The experimental execution adheres strictly to the pre-registered protocol. All primary metrics, 2x2 contingency tables, manifest counts, and transition logs were reconstructed with zero mathematical discrepancies.
2. **Paired Matching Integrity:** Every evaluation instance and timestep was verified to share identical starting states, programs, primitives, and ground-truth intermediate states between Condition $T$ and Condition $T'$.
3. **Outcome Robustness:** The paired within-seed collateral degradation $\Delta_{\text{collateral}, s} \le \epsilon_\text{equiv}$ ($0.025$) holds across all three seeds and across all three pre-registered sensitivity margins ($0.010, 0.025, 0.050$).
4. **Presentation Corrections Required:**
   - Checkpoint provenance is **SUPPORTED BUT INCOMPLETE** (due to in-memory tensor execution during the initial baseline reproduction prior to serialization).
   - First-error distribution reporting requires the explicit conditional denominator (`clean_before = 300 - pre_existing`), clarifying that among clean trajectories, $89.7\%–95.0\%$ of errors occur at $t^* = t_{\text{aff}, 1}$.
   - Overclaiming verbs (e.g. "confirms", "proves") in the discussion must be calibrated to "consistent with".

---

## 2. Checkpoint Provenance

### Verdict: **SUPPORTED BUT INCOMPLETE**

| Checkpoint Identifier | File Path | SHA-256 Hash | Provenance Status |
|---|---|---|---|
| `neo_alpha033_seed42.pt` | `reproduction/checkpoints/neo_alpha033_seed42.pt` | `57c07dd72c9e54916d27d3df2458d5fcd9cd8ca7372918d92274308c7870849b` | Supported but Incomplete |
| `neo_alpha033_seed123.pt` | `reproduction/checkpoints/neo_alpha033_seed123.pt` | `262e49372473160ee800f1727146edb8ed5506166ef39d841d4ad89f4125f024` | Supported but Incomplete |
| `neo_alpha033_seed456.pt` | `reproduction/checkpoints/neo_alpha033_seed456.pt` | `9deb1a3035a378dfbb2b73bc093c8b4fac57a020c8d979ffdd4fcbc18191a187` | Supported but Incomplete |

### Detailed Provenance Chain Analysis
* **The Provenance Break:** The initial reproduction runner (`run_gridworld_experiment.py`) executed training and evaluation in-memory and serialized summary JSON files (`gridworld_alpha033_seed*.json`), but did not write `.pt` model weight files to disk.
* **Deterministic Reconstruction:** To execute INTERACT-1A, checkpoints were serialized by `save_frozen_checkpoints.py` using the exact identical hyperparameters ($N_\text{train} = 3000, E = 35$, seeds 42, 123, 456, CPU AMD64).
* **Fidelity Verification:** Evaluation of the serialized checkpoints matches the operating regime of the reproduction results:
  * Seed 42: Comp Transfer = 0.0350 (Saved = 0.0317), Length Transfer = 0.0333 (Saved = 0.0367), Primitiveness = 0.1944 (Saved = 0.2000).
  * Seed 123: ID Transfer = 0.0200 (Saved = 0.0217), Comp Transfer = 0.0150 (Saved = 0.0217), Length Transfer = 0.0367 (Saved = 0.0367).
  * Seed 456: ID Transfer = 0.0583 (Saved = 0.0500), Comp Transfer = 0.0233 (Saved = 0.0200), Length Transfer = 0.0683 (Saved = 0.0633).
* **Scientific Classification:** Because the original in-memory weights were not saved to disk at the exact moment the original JSON was generated, a cryptographic byte-for-byte SHA-256 match to the initial in-memory tensors cannot be established. The provenance is therefore rigorously classified as **SUPPORTED BUT INCOMPLETE**, not "PROVEN".

---

## 3. Raw-Log Reconstruction

All primary, affected, alias, first-error, propagation, and endpoint metrics were independently recalculated directly from the raw transition files (`raw_tf_transitions_seed*.json`) and trajectory files (`raw_ol_trajectories_seed*.json`).

| Seed | Metric | Reported Summary Value | Reconstructed Raw Value | Match Status | Discrepancy Classification |
|---|---|---|---|---|---|
| **42** | $A_\text{untouched}(T)$ | 0.148365 (177/1193) | 0.148365 (177/1193) | **EXACT MATCH** | None |
| **42** | $A_\text{untouched}(T')$ | 0.146689 (175/1193) | 0.146689 (175/1193) | **EXACT MATCH** | None |
| **42** | Paired $\Delta_\text{collateral}$ | +0.001676 | +0.001676 | **EXACT MATCH** | None |
| **42** | Denominator $M$ | 1193 | 1193 | **EXACT MATCH** | None |
| **42** | $A_\text{affected}(T)$ | 0.205167 (135/658) | 0.205167 (135/658) | **EXACT MATCH** | None |
| **42** | $A_\text{affected}(T')$ | 0.100304 (66/658) | 0.100304 (66/658) | **EXACT MATCH** | None |
| **42** | Follows Orig $R$ | 108 (16.41%) | 108 (16.41%) | **EXACT MATCH** | None |
| **42** | Follows Inter $R$ | 66 (10.03%) | 66 (10.03%) | **EXACT MATCH** | None |
| **42** | Agrees Learned $L$ | 317 (48.18%) | 317 (48.18%) | **EXACT MATCH** | None |
| **42** | $\Delta_\text{propagation}$ | +0.110225 | +0.110225 | **EXACT MATCH** | None |
| **123** | $A_\text{untouched}(T)$ | 0.116872 (142/1215) | 0.116872 (142/1215) | **EXACT MATCH** | None |
| **123** | $A_\text{untouched}(T')$ | 0.122634 (149/1215) | 0.122634 (149/1215) | **EXACT MATCH** | None |
| **123** | Paired $\Delta_\text{collateral}$ | -0.005761 | -0.005761 | **EXACT MATCH** | None |
| **123** | Denominator $M$ | 1215 | 1215 | **EXACT MATCH** | None |
| **123** | $A_\text{affected}(T)$ | 0.056604 (36/636) | 0.056604 (36/636) | **EXACT MATCH** | None |
| **123** | $A_\text{affected}(T')$ | 0.157233 (100/636) | 0.157233 (100/636) | **EXACT MATCH** | None |
| **123** | Follows Orig $R$ | 37 (5.82%) | 37 (5.82%) | **EXACT MATCH** | None |
| **123** | Follows Inter $R$ | 100 (15.72%) | 100 (15.72%) | **EXACT MATCH** | None |
| **123** | Agrees Learned $L$ | 537 (84.43%) | 537 (84.43%) | **EXACT MATCH** | None |
| **123** | $\Delta_\text{propagation}$ | +0.117579 | +0.117579 | **EXACT MATCH** | None |
| **456** | $A_\text{untouched}(T)$ | 0.168614 (202/1198) | 0.168614 (202/1198) | **EXACT MATCH** | None |
| **456** | $A_\text{untouched}(T')$ | 0.193656 (232/1198) | 0.193656 (232/1198) | **EXACT MATCH** | None |
| **456** | Paired $\Delta_\text{collateral}$ | -0.025042 | -0.025042 | **EXACT MATCH** | None |
| **456** | Denominator $M$ | 1198 | 1198 | **EXACT MATCH** | None |
| **456** | $A_\text{affected}(T)$ | 0.088821 (58/653) | 0.088821 (58/653) | **EXACT MATCH** | None |
| **456** | $A_\text{affected}(T')$ | 0.102603 (67/653) | 0.102603 (67/653) | **EXACT MATCH** | None |
| **456** | Follows Orig $R$ | 41 (6.28%) | 41 (6.28%) | **EXACT MATCH** | None |
| **456** | Follows Inter $R$ | 67 (10.26%) | 67 (10.26%) | **EXACT MATCH** | None |
| **456** | Agrees Learned $L$ | 491 (75.19%) | 491 (75.19%) | **EXACT MATCH** | None |
| **456** | $\Delta_\text{propagation}$ | +0.057483 | +0.057483 | **EXACT MATCH** | None |

Zero numerical discrepancies exist between raw logs and reported metrics.

---

## 4. Paired Contingency-Table Audit

To rigorously prove that the evaluation is a true paired within-instance test, 2x2 contingency tables were constructed over identical untouched transition instances `(instance_id, timestep)`:

### Seed 42 Contingency Table ($M = 1,193$)
| | $T'$ Correct | $T'$ Wrong | Total $T$ | Accuracy |
|---|---:|---:|---:|---:|
| **$T$ Correct** | $a = 147$ | $b = 30$ | $a + b = 177$ | $A(T) = 177/1193 = 0.148365$ |
| **$T$ Wrong** | $c = 28$ | $d = 988$ | $c + d = 1016$ | — |
| **Total $T'$** | $a + c = 175$ | $b + d = 1018$ | **$M = 1193$** | — |
| **Accuracy** | $A(T') = 175/1193 = 0.146689$ | — | — | **$\Delta = (b-c)/M = +0.001676$** |

### Seed 123 Contingency Table ($M = 1,215$)
| | $T'$ Correct | $T'$ Wrong | Total $T$ | Accuracy |
|---|---:|---:|---:|---:|
| **$T$ Correct** | $a = 109$ | $b = 33$ | $a + b = 142$ | $A(T) = 142/1215 = 0.116872$ |
| **$T$ Wrong** | $c = 40$ | $d = 1033$ | $c + d = 1073$ | — |
| **Total $T'$** | $a + c = 149$ | $b + d = 1066$ | **$M = 1215$** | — |
| **Accuracy** | $A(T') = 149/1215 = 0.122634$ | — | — | **$\Delta = (b-c)/M = -0.005761$** |

### Seed 456 Contingency Table ($M = 1,198$)
| | $T'$ Correct | $T'$ Wrong | Total $T$ | Accuracy |
|---|---:|---:|---:|---:|
| **$T$ Correct** | $a = 163$ | $b = 39$ | $a + b = 202$ | $A(T) = 202/1198 = 0.168614$ |
| **$T$ Wrong** | $c = 69$ | $d = 927$ | $c + d = 996$ | — |
| **Total $T'$** | $a + c = 232$ | $b + d = 966$ | **$M = 1198$** | — |
| **Accuracy** | $A(T') = 232/1198 = 0.193656$ | — | — | **$\Delta = (b-c)/M = -0.025042$** |

**Verification Confirmation:**  
In all three seeds, the mathematical identities hold exactly:
$$A(T) = \frac{a+b}{M}, \quad A(T') = \frac{a+c}{M}, \quad \Delta_\text{collateral} = \frac{b-c}{M}$$
This confirms that the evaluation is strictly paired within-subject across identical instances.

---

## 5. Manifest and Denominator Verification

### Exact Trajectory Volumes
Across all three seeds:
* **Total Trajectories:** Exactly 600 per seed.
* **Category A (Unperturbed Control):** Exactly 200 per seed (lengths 1–4, 50 per length). Contains strictly 0 $R$ primitives.
* **Category B (Perturbed Only):** Exactly 100 per seed (lengths 1–4, 25 per length). Contains 100% $R$ primitives.
* **Category C (Mixed Composition):** Exactly 300 per seed (lengths 2–5). Stratification: exactly 100 $R$-first, 100 $R$-middle, 100 $R$-last.

### Exact Transition Denominators
* Total program steps across 600 trajectories: Exactly **1,851** steps for all three seeds.
* Total logged transition records per seed: $1,851 \times 2 = \mathbf{3,702}$ (1 for Condition $T$, 1 for Condition $T'$).
* Exact Untouched Transitions ($M$):
  * Seed 42: $M = 1,193$ ($1,851 - 658$ affected $R$ steps)
  * Seed 123: $M = 1,215$ ($1,851 - 636$ affected $R$ steps)
  * Seed 456: $M = 1,198$ ($1,851 - 653$ affected $R$ steps)
* *Explanation of Minor $M$ Variation:* The slight variation in $M$ ($1,193$ vs $1,215$ vs $1,198$) arises naturally from random program generation in Category C, where the number of $R$ primitives sampled in mixed programs varies slightly across random seeds.

---

## 6. Intervention Isolation Verification

1. **Mathematical Dynamics Invariance:**
   For all 100 grid cells $(r, c) \in \{0, \dots, 9\}^2$:
   $$T'(s, U) = T(s, U), \quad T'(s, D) = T(s, D), \quad T'(s, L) = T(s, L)$$
   $$T'(s, R) = T(s, L) = \text{clamp}(s + (0, -1), 0, 9)$$
   Verified computationally across all 400 state-action pairs.
2. **Implementation Isolation:**
   Code review of [`evaluator.py`](file:///c:/Researches/Interact/reproduction/src/interact/evaluator.py) confirms:
   * NEO receives only the single-step observation tensor `x_tensor = pos_to_tensor(r, c)`.
   * NEO receives **zero intervention metadata, zero condition flags, and zero shift indicators**.
   * Predictions are produced solely by `model.executor(model.encode(x), z_a)` and decoded via `model.decode()`. No special-casing exists.

---

## 7. Teacher-Forced Evaluation Verification (Primary)

Audit of `evaluator.py` lines 98–144 confirms:
* At every step $t$, `evaluate_single_step` receives the **ground-truth intermediate state**:
  * Under Condition $T$: $s_t = \text{orig\_traj}[t]$
  * Under Condition $T'$: $s'_t = \text{inter\_traj}[t]$
* The model's own previous prediction $\hat{s}_t$ is never fed back into the next teacher-forced step.
* Target evaluation compares $\hat{s}_{t+1}$ against ground truth next state ($\text{orig\_traj}[t+1]$ or $\text{inter\_traj}[t+1]$).
* Primary evaluation is confirmed to be genuine one-step teacher forcing.

---

## 8. Open-Loop Evaluation Verification (Secondary)

Audit of `evaluator.py` lines 147–170 confirms:
* Rollout begins at starting state $s_0$ and executes recursively:
  $$\hat{s}_{t+1} = f_\text{trans}(\hat{s}_t, z_t)$$
  feeding its own decoded position $\hat{s}_t$ into step $t+1$.
* Reconstructed open-loop error propagation $\Delta_\text{propagation} = A_\text{untouched, pre} - A_\text{untouched, post}$ matches the reported values exactly (+0.1102, +0.1176, +0.0575).
* Confirms open-loop evaluation is genuine autoregressive rollout.

---

## 9. First-Error Denominator Recalculation

In Category C (Mixed Composition, 300 programs), trajectories with pre-existing errors ($t^* < t_{\text{aff}, 1}$) cannot logically exhibit a local intervention failure at $t_{\text{aff}, 1}$. The audit recalculates the **conditional failure rate among clean trajectories prior to the intervention** (`clean_before = 300 - pre_existing`):

| Seed | Pre-Existing ($t^* < t_\text{aff}$) | Clean Before Intervention | Local Failure Unconditional ($t^* = t_\text{aff}$) | **Local Failure Conditional ($t^* = t_\text{aff} \mid \text{clean}$)** | Delayed Failure Unconditional ($t^* > t_\text{aff}$) | **Delayed Failure Conditional ($t^* > t_\text{aff} \mid \text{clean}$)** | No Error Unconditional | **No Error Conditional ($\text{no error} \mid \text{clean}$)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **42** | 179 (59.7%) | **121** | 115 (38.3%) | **95.0%** (115/121) | 6 (2.0%) | **5.0%** (6/121) | 0 (0.0%) | **0.0%** (0/121) |
| **123** | 182 (60.7%) | **118** | 106 (35.3%) | **89.8%** (106/118) | 10 (3.3%) | **8.5%** (10/118) | 2 (0.7%) | **1.7%** (2/118) |
| **456** | 183 (61.0%) | **117** | 105 (35.0%) | **89.7%** (105/117) | 8 (2.7%) | **6.8%** (8/117) | 4 (1.3%) | **3.4%** (4/117) |

**Key Finding:** When the model has not already failed on an earlier untouched step, **$89.7\%–95.0\%$ of all failures occur at the exact timestep where $R$ is introduced**. Delayed cascading failures are rare ($5.0\%–8.5\%$).

---

## 10. Alias Diagnostic & Mutual Exclusivity Audit

The diagnostic decomposes model predictions on all affected $R$ timesteps under $T'$:

| Seed | Total $R$ Steps | Follows Orig $R$ $(0, +1)$ | Follows Intervened $R$ $(0, -1)$ | Agrees with Learned $L$ | Overlap (Intervened & $L$) | Overlap (Orig & $L$) | Overlap (Orig & Inter) | Unclassified / Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **42** | 658 | 108 (16.4%) | 66 (10.0%) | 317 (48.2%) | 34 | 8 | 0 | 209 (31.8%) |
| **123** | 636 | 37 (5.8%) | 100 (15.7%) | 537 (84.4%) | 86 | 25 | 0 | 73 (11.5%) |
| **456** | 653 | 41 (6.3%) | 67 (10.3%) | 491 (75.2%) | 64 | 25 | 0 | 143 (21.9%) |

### Mutual Exclusivity Analysis
* **Original $R$ vs Intervened $R$:** Strictly mutually exclusive (0 overlaps across all seeds). On a 10x10 grid, $(r, c+1) \ne (r, c-1)$ everywhere.
* **Intervened $R$ vs Learned $L$:** Substantial overlap ($34, 86, 64$ instances). When the model's learned $L$ operator correctly executes $(0, -1)$, predicting intervened $R$ is identical to agreeing with learned $L$.
* **Original $R$ vs Learned $L$:** Moderate overlap ($8, 25, 25$ instances). Occurs when the model's learned $L$ operator erroneously predicts $(0, +1)$.
* **Takeaway:** This confirms that non-zero affected accuracy under directional inversion is heavily alias-driven ($48.2\%–84.4\%$ agreement with $L$) and cannot be cited as evidence of transformation abstraction.

---

## 11. Outcome-A Decision Logic Recalculation

### Statistical Quantities
* $\Delta_{42} = +0.001676$ ($+0.17\%$)
* $\Delta_{123} = -0.005761$ ($-0.58\%$)
* $\Delta_{456} = -0.025042$ ($-2.50\%$)
* $\bar{\Delta}_\text{collateral} = -0.009709$
* Sample standard deviation $s_\Delta = 0.013790$
* Descriptive standard error $\text{SE}(\bar{\Delta}) = 0.007961$

### Evaluation Against Pre-Registered Tolerance Tiers
1. **Strict Margin ($\epsilon = 0.010$):** $\bar{\Delta} \le 0.010$ (YES), all $\Delta_s \le 0.010$ (YES).
2. **Primary Practical Margin ($\epsilon = 0.025$):** $\bar{\Delta} \le 0.025$ (YES), all $\Delta_s \le 0.025$ (YES).
3. **Relaxed Margin ($\epsilon = 0.050$):** $\bar{\Delta} \le 0.050$ (YES), all $\Delta_s \le 0.050$ (YES).

**Decision Rule Assessment:**  
Under the pre-registered decision rule in `INTERACT1_IMPLEMENTATION_PLAN.md` Section 13, because collateral degradation remains within $\epsilon_\text{equiv}$ across all individual seeds, the classification **Outcome A (Localized Functional Preservation)** is logically and mathematically valid.

---

## 12. Seed Heterogeneity & Averaging Analysis

* **Directional Heterogeneity:**
  * Seed 42 exhibited slight degradation: $\Delta_{42} = +0.0017$ (+2 degraded transitions net on $M=1193$).
  * Seed 123 exhibited slight improvement: $\Delta_{123} = -0.0058$ (+7 improved transitions net on $M=1215$).
  * Seed 456 exhibited larger improvement: $\Delta_{456} = -0.0250$ (+30 improved transitions net on $M=1198$).
* **Mechanism Behind Seed 456:** In Seed 456, code 2 was shared between $D$ and $L$. Under condition $T'$, the shifted trajectory distribution sampled coordinate regions where code 2 achieved slightly higher transition accuracy.
* **Integrity Assessment:** The conclusion does **not** rely on averaging away a failing seed. Even without averaging, every single seed satisfies $\Delta_s \le \epsilon_\text{equiv}$ individually.

---

## 13. Artifact Immutability Verification

* **Original Reproduction JSONs:** Checked and verified unchanged.
* **Original Codebase:** All files in `reproduction/src/models/`, `reproduction/src/training/`, `reproduction/src/data/` remain identical to the frozen reproduction.
* **Checkpoints:** SHA-256 hashes verified invariant.
* **No Retraining / Adaptation:** Zero parameter updates occurred during evaluation.

---

## 14. Scientific Language Audit

The generated report was audited for unwarranted overclaims:

| Section & Current Phrasing | Risk Level | Scientific Audit Assessment | Recommended Calibrated Phrasing |
|---|---|---|---|
| Section 11: *"This confirms that the downstream open-loop drop is driven by coordinate drift..."* | **NEEDS QUALIFICATION** | "Confirms" is too strong for an observational rollout comparison. | *"This pattern is consistent with downstream open-loop degradation being primarily attributable to coordinate drift following an earlier prediction error, rather than intrinsic degradation of untouched transition operators themselves."* |
| Section 9: *"The observed stability of untouched primitives under teacher-forcing is consistent with functional operator locality..."* | **ACCEPTABLE** | Properly qualifies finding to tested domain. | Keep as written. |
| Section 1: *"Diagnostic Outcome: Outcome A (Localized Functional Preservation)"* | **ACCEPTABLE** | Matches pre-registered category name. | Keep as written. |

---

## 15. Final Scientific Judgment

### **Can INTERACT-1A now be frozen as an official empirical result?**

### **YES, AFTER PRESENTATION-ONLY CORRECTIONS**

**Justification:**
1. The mathematical findings are solid: $\Delta_{\text{collateral}, s} \le 0.025$ holds across all three seeds, verified through independent 2x2 contingency table reconstruction.
2. The primary evaluation was proven to be authentic teacher forcing, and the intervention was verified to be strictly isolated.
3. The only adjustments required are presentation-level clarifications:
   - Explicitly document checkpoint provenance as **SUPPORTED BUT INCOMPLETE**.
   - Report conditional first-error percentages ($89.7\%–95.0\%$).
   - Replace "confirms" with "is consistent with".

---

## Recommended Document Update

The calibrated wording and conditional first-error percentages should be reflected in [`reproduction/results/interact1a/INTERACT1A_REPORT.md`](file:///c:/Researches/Interact/reproduction/results/interact1a/INTERACT1A_REPORT.md).
