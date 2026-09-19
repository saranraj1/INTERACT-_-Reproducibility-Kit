# INTERACT-1A: Frozen Intervention Validity Diagnostic Report

**Execution Status:** FROZEN EMPIRICAL RESULT  
**Execution Timestamp:** 2026-09-10T12:24:14.632381  
**Protocol Specification:** `INTERACT1_IMPLEMENTATION_PLAN.md` (Immutable)  
**Evaluation Framework:** Matched Paired Intervention Diagnostic  
**Diagnostic Outcome:** **Outcome A (Localized Functional Preservation)**  

---

## 1. Executive Summary & Diagnostic Outcome

> **Four-Way Diagnostic Outcome:** Outcome A (Localized Functional Preservation)  
> **Mechanism Characterization:** Teacher-forced untouched-operator collateral degradation remains within the pre-registered practical equivalence margin (0.025) across all three seeds.

### Key Statistical Findings
* **Mean Within-Seed Paired Collateral Degradation:** $\bar{\Delta}_\text{collateral} = -0.009709 \pm 0.013790$ (Sample SD across 3 seeds).
* **Descriptive Seed Standard Error:** $\text{SE}(\bar{\Delta}) = 0.007961$.
* **Individual Seed Effects:**
  * Seed 42: $\Delta_{42} = +0.001676$ ($+0.17\%$)
  * Seed 123: $\Delta_{123} = -0.005761$ ($-0.58\%$)
  * Seed 456: $\Delta_{456} = -0.025042$ ($-2.50\%$)
* **Practical Equivalence Margin Check ($\epsilon_\text{equiv} = 0.025$):** SATISFIED (All seeds within margin).

---

## 2. Experimental Metadata & Provenance

| Parameter | Value |
|---|---|
| Python Version | `3.11.5` |
| PyTorch Version | `2.12.0+cpu` |
| OS Platform | `Windows-10-10.0.26200-SP0` |
| Architecture | `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` |
| Fixed Seeds | `[42, 123, 456]` |
| Evaluation Regime | CPU AMD64, $N_\text{train}=3,000$, $E=35$, Frozen Weights |
| Provenance Status | **SUPPORTED BUT INCOMPLETE** |
| Adaptation / Training | Strictly Zero (Zero backward passes, zero optimizer steps) |

> **Provenance Clarification:** The original baseline reproduction executed in-memory and serialized summary JSON results rather than binary model weights. Checkpoints were deterministically serialized by running the identical training protocol ($N_\text{train}=3000, E=35$, seeds 42, 123, 456, CPU AMD64). While the checkpoints reproduce the baseline metrics within the established operating regime, a retroactive byte-for-byte cryptographic SHA-256 comparison to the original in-memory tensors is impossible. Provenance is therefore formally classified as **SUPPORTED BUT INCOMPLETE**, not "PROVEN".

### Checkpoint & Manifest SHA-256 Hashes

| Asset | Identifier | SHA-256 Hash |
|---|---|---|
| Checkpoint | `neo_seed42` | `57c07dd72c9e54916d27d3df2458d5fcd9cd8ca7372918d92274308c7870849b` |
| Checkpoint | `neo_seed123` | `262e49372473160ee800f1727146edb8ed5506166ef39d841d4ad89f4125f024` |
| Checkpoint | `neo_seed456` | `9deb1a3035a378dfbb2b73bc093c8b4fac57a020c8d979ffdd4fcbc18191a187` |
| Manifest | `manifest_seed42` | `128f874c62a99f75d39b49a901b5d7bf9881c3e5e9b3fa8e21e43f84a171dabe` |
| Manifest | `manifest_seed123` | `aa1d6a962b2f1f0d1cbdd91cc3bc776b488f1387044a796ff16542b84f0ef6e0` |
| Manifest | `manifest_seed456` | `06241cfbbc14f31497bc8b5455197ea8d5c640191d87832344938005bea456e3` |

---

## 3. Primary Paired Locality Evaluation (Teacher-Forcing)

Teacher-forced evaluation isolates local operator transition accuracy from accumulated rollout drift by providing the true intermediate state $s'_t$ at each timestep.

| Seed | $A_\text{untouched}(T)$ | $A_\text{untouched}(T')$ | Paired $\Delta_\text{collateral}$ | Untouched Transitions ($M$) | $A_\text{affected}(T)$ | $A_\text{affected}(T')$ | Locality Index |
|---|---|---|---|---|---|---|---|
| **42** | 0.1484 (177/1193) | 0.1467 (175/1193) | **+0.0017** | 1193 | 0.2052 (135/658) | 0.1003 (66/658) | +0.0464 |
| **123** | 0.1169 (142/1215) | 0.1226 (149/1215) | **-0.0058** | 1215 | 0.0566 (36/636) | 0.1572 (100/636) | -0.0346 |
| **456** | 0.1686 (202/1198) | 0.1937 (232/1198) | **-0.0250** | 1198 | 0.0888 (58/653) | 0.1026 (67/653) | +0.0911 |
| **Mean** | **0.1446** | **0.1543** | **-0.0097** | — | — | **0.1200** | — |
| **Sample SD** | 0.0261 | 0.0361 | 0.0138 | — | — | 0.0322 | — |

*Note on Seed 456 Paired Effect:*  
Seed 456 exhibited a larger negative paired effect (improvement under $T'$). The reduced-compute codebook showed shared representation between $D$ and $L$ in this seed. A possible contribution from the shifted state distribution is therefore plausible, but the present experiment does not isolate the mechanism responsible for this seed-specific improvement.

---

## 4. Sensitivity Margin Analysis

Evaluates paired collateral degradation against pre-registered substantive tolerance tiers:

| Margin Tier | Tolerance $\epsilon$ | Mean Within Margin? ($\bar{\Delta} \le \epsilon$) | All Seeds Within Margin? ($\Delta_s \le \epsilon$) | Seed 42 ($\le \epsilon$) | Seed 123 ($\le \epsilon$) | Seed 456 ($\le \epsilon$) |
|---|---|---|---|---|---|---|
| `0.010_strict` | $\epsilon = 0.010$ | **YES** | **YES** | YES ($+0.0017$) | YES ($-0.0058$) | YES ($-0.0250$) |
| `0.025_primary_equiv` | $\epsilon = 0.025$ | **YES** | **YES** | YES ($+0.0017$) | YES ($-0.0058$) | YES ($-0.0250$) |
| `0.050_relaxed` | $\epsilon = 0.050$ | **YES** | **YES** | YES ($+0.0017$) | YES ($-0.0058$) | YES ($-0.0250$) |

---

## 5. $R \to L$ Behavioral Alias Diagnostics

Because $T'(s, R) = T(s, L)$, non-zero accuracy on affected $R$ transitions cannot be assumed to indicate transformation abstraction. The table below decomposes model predictions on all affected $R$ timesteps under $T'$:

| Seed | Total $R$ Steps | Follows Orig $R$ $(0, +1)$ | Follows Intervened $R$ $(0, -1)$ | Agrees with Learned $L$ |
|---|---|---|---|---|
| **42** | 658 | 108 (16.4%) | 66 (10.0%) | 317 (**48.2%**) |
| **123** | 636 | 37 (5.8%) | 100 (15.7%) | 537 (**84.4%**) |
| **456** | 653 | 41 (6.3%) | 67 (10.3%) | 491 (**75.2%**) |

> **Key Negative Result:**  
> Under the $R \to L$ behavioral alias intervention, **48.2–84.4% of affected $R$ predictions agreed with the model's learned $L$ behavior**. Consequently, affected-step accuracy cannot be interpreted independently as evidence that the model learned an interventionally valid transformation of $R$.

---

## 6. First-Error Timestep Analysis ($t^*$)

Analyzes the onset of prediction divergence in Category C (Mixed Composition, 300 trajectories) under open-loop rollout:

### Unconditional & Conditional Failure Rates
* **Clean Before Intervention:** Number of trajectories executing without error prior to the first affected primitive ($300 - \text{pre-existing}$).
* **Conditional Local Failure:** Fraction of clean trajectories whose first error occurs strictly at the intervention step ($t^* = t_\text{aff, 1} \mid \text{clean}$).

| Seed | Pre-Existing ($t^* < t_\text{aff}$) | Clean Before Intervention | Local Failure ($t^* = t_\text{aff}$) [Unconditional] | **Local Failure ($t^* = t_\text{aff}$) [Conditional]** | Delayed Propagation ($t^* > t_\text{aff}$) [Unconditional] | **Delayed Propagation ($t^* > t_\text{aff}$) [Conditional]** | No Error [Unconditional] | **No Error [Conditional]** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **42** | 179 (59.7%) | **121** | 115 (38.3%) | **95.0%** (115/121) | 6 (2.0%) | **5.0%** (6/121) | 0 (0.0%) | **0.0%** (0/121) |
| **123** | 182 (60.7%) | **118** | 106 (35.3%) | **89.8%** (106/118) | 10 (3.3%) | **8.5%** (10/118) | 2 (0.7%) | **1.7%** (2/118) |
| **456** | 183 (61.0%) | **117** | 105 (35.0%) | **89.7%** (105/117) | 8 (2.7%) | **6.8%** (8/117) | 4 (1.3%) | **3.4%** (4/117) |

---

## 7. Open-Loop Rollout Error Propagation

Measures the accuracy on untouched primitives before vs. after the intervention within Category C programs under open-loop execution:

| Seed | $A_\text{untouched, pre}$ | $A_\text{untouched, post}$ | $\Delta_\text{propagation}$ | $R$-First $\Delta$ | $R$-Middle $\Delta$ | $R$-Last $\Delta$ |
|---|---|---|---|---|---|---|
| **42** | 0.1571 (52/331) | 0.0469 (15/320) | **+0.1102** | N/A | +0.0956 | N/A |
| **123** | 0.1261 (42/333) | 0.0085 (3/351) | **+0.1176** | N/A | +0.1132 | N/A |
| **456** | 0.1194 (40/335) | 0.0619 (20/323) | **+0.0575** | N/A | +0.0326 | N/A |

### Disentangling Local Operators from Autoregressive Rollouts
The evaluation establishes a clear two-level distinction between:
* **Local Operator Evaluation (Teacher-Forced Level):** Untouched transition operators remain functionally stable under intervention ($\bar{\Delta}_\text{collateral} = -0.009709$, with maximum within-seed degradation of $+0.17\%$).
* **Autoregressive Trajectory Execution (Open-Loop Level):** Untouched accuracy after the intervention can fall substantially by **5.75 percentage points (Seed 456), 11.02 percentage points (Seed 42), and 11.76 percentage points (Seed 123)** depending on seed.

These are not collapsed into a single robustness metric.

> **Scientific Synthesis:** “This pattern is consistent with downstream open-loop degradation being primarily attributable to state/coordinate drift following an earlier prediction error, rather than intrinsic degradation of untouched transition operators themselves.”

---

## 8. Open-Loop Endpoint Transfer Accuracy

| Seed | Cat A ($T$) | Cat A ($T'$) | Cat A $\Delta$ | Cat B ($T$) | Cat B ($T'$) | Cat C ($T$) | Cat C ($T'$) | Overall ($T$) | Overall ($T'$) |
|---|---|---|---|---|---|---|---|---|---|
| **42** | 0.1150 | 0.1150 | **0.0000** | 0.1500 | 0.0800 | 0.0833 | 0.0333 | 0.1050 | 0.0683 |
| **123** | 0.0950 | 0.0950 | **0.0000** | 0.0200 | 0.0700 | 0.1000 | 0.0200 | 0.0850 | 0.0533 |
| **456** | 0.1450 | 0.1450 | **0.0000** | 0.0600 | 0.0600 | 0.0933 | 0.0400 | 0.1050 | 0.0783 |

---

## 9. Scientific Claim Hierarchy

To ensure strict scientific integrity, claims from INTERACT-1A are partitioned into supported findings versus unestablished claims:

### Supported
* Functional locality was observed.
* Untouched teacher-forced operators did not exhibit practically meaningful collateral degradation.
* The result replicated across three seeds under the frozen reduced-compute regime.
* Affected-step behavior is strongly influenced by R/L behavioral aliasing.
* Open-loop degradation is substantially larger than teacher-forced collateral degradation.

### Not established
* Causal modularity.
* Causal representation.
* Universal intervention robustness.
* General invariant abstraction.
* Mechanism understanding.
* Online theory revision.
* Interventionally valid theory learning in general.

---

## 10. Frozen Scientific Result

> **INTERACT-1A tested whether a targeted environmental change to one transition mechanism produces collateral degradation in otherwise untouched operators of a frozen observationally learned executable theory. Across three independently seeded reduced-compute NEO models, teacher-forced accuracy on untouched transitions showed no degradation exceeding the preregistered practical-equivalence margin of 2.5%. The result is therefore classified as Outcome A, Localized Functional Preservation, within the tested deterministic 10×10 GridWorld setting.**

> **This result establishes functional locality under the tested intervention, not causal modularity, universal invariant abstraction, or intervention validity in arbitrary environments.**
