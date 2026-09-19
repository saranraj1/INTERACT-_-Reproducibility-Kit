# Experiment E4 (v1.2) Final Experiment Report
## Causal Isolation of Sample Multiplicity and Optimization Exposure on Frozen-Latent Spatial Grounding

**Document Identifier:** `INTERACT-E4-FINAL-REPORT-V1.2`  
**Governance Authority:** Explicit Human Scientific & Execution Authorization (Saran Raj U, PI, 2026-09-18 21:19 IST)  
**Authoritative Pre-Registration:** [`reproduction/neo_causal_isolation_v2_1/E4_minimal_causal_intervention_preregistration.md`](file:///c:/Researches/Interact/reproduction/neo_causal_isolation_v2_1/E4_minimal_causal_intervention_preregistration.md) (`INTERACT-E4-PREREGISTRATION-V1.2-FROZEN`)  
**Execution Namespace:** `reproduction/neo_causal_isolation_v2_1/execution/E4_results/`  
**Execution Horizon:** 2026-09-18T15:56:56Z to 2026-09-18T16:11:08Z (Total Runtime: 852.43 seconds)  
**Final Governance Status:** **E4 = EXECUTION COMPLETE | INTERACT = AWAITING READ-ONLY POST-EXECUTION FORENSIC AUDIT**

---

## 1. Executive Summary & Pre-Launch Compliance

Experiment E4 was executed to directly test whether the spatial validation deficit observed in Experiment E3 Stage 1 ($75.03\% \pm 8.90\%$ vs. $\ge 98.0\%$ benchmark) was caused by **insufficient sample-pool multiplicity / stochastic transition omission** or **optimization under-exposure**, versus an **asymptotic generalization ceiling imposed by frozen StateVAE representation geometry**.

All 14 pre-launch invariants were certified prior to execution:
1. Specification locked to `INTERACT-E4-PREREGISTRATION-V1.2-FROZEN`.
2. Human execution authorization recorded as `AUTHORIZE EXECUTION` (confirmed by PI Saran Raj U).
3. Conditions strictly restricted to the authorized $2 \times 2$ factorial matrix ($C_1, C_2, C_3, C_4$).
4. Authorized seed set strictly preserved: $\{42, 123, 456\}$ ($N = 3$).
5. Stage 2 (TheoryProgrammer induction) strictly disabled.
6. Zero hyperparameter tuning or optimizer changes.
7. Nested/prefix-preserving dataset relation ($D_{2,500} \subset D_{10,000}$) strictly enforced via single-stream deterministic generation.
8. Frozen DataLoader semantics (`batch_size=64, shuffle=True, drop_last=False`) strictly maintained.
9. Termination governed strictly by global optimizer update steps ($S \in \{1,000, 4,000\}$).
10. Historical E3 checkpoints and scripts verified cryptographically immutable.
11. All execution outputs strictly sequestered in `reproduction/neo_causal_isolation_v2_1/execution/E4_results/`.

**Execution Outcome:** Exactly **12 / 12 authorized runs completed successfully** without infrastructure failures, parameter drift, or early termination.

---

## 2. Experimental Design Matrix & Presentation Accounting

```
+=================================================================================================================================+
| EXPERIMENT E4 FACTORIAL DESIGN MATRIX & EXACT PRESENTATION AUDIT                                                                |
+=================================================================================================================================+
| Condition | Dataset Pool (N) | Target Steps (S) | DataLoader Passes | Exact Presentations | Pres. / 320 Tuple | Causal Role     |
|:----------|:-----------------|:-----------------|:------------------|:--------------------|:-------------------|:----------------|
| **C1**    | 2,500 tuples     | 1,000 steps      | 25.000 passes     | 62,500 instances    | 195.3125 pres.     | Baseline E3 Rep.|
| **C2**    | 2,500 tuples     | 4,000 steps      | 100.000 passes    | 250,000 instances   | 781.2500 pres.     | Exposure Control|
| **C3**    | 10,000 tuples    | 1,000 steps      | 6.3694 passes     | 63,712 instances    | 199.1000 pres.     | Multiplicity Ctrl|
| **C4**    | 10,000 tuples    | 4,000 steps      | 25.4777 passes    | 254,800 instances   | 796.2500 pres.     | Joint Scaling   |
+=================================================================================================================================+
```

- **Exact Presentation Matching:** Every single run achieved its exact mathematical presentation count (62,500 in C1; 250,000 in C2; 63,712 in C3; 254,800 in C4).
- **Exact Historical Parity:** Condition C1 reproduced the frozen historical E3 Stage 1 validation accuracies to the exact decimal point across all three seeds:
  - Seed 42: **85.30%** (E3: 85.30%)
  - Seed 123: **70.30%** (E3: 70.30%)
  - Seed 456: **69.50%** (E3: 69.50%)
  - Mean: **75.03% ± 8.90%** (E3: 75.03% ± 8.90%)

---

## 3. Primary Endpoint Results

The sole primary endpoint is **held-out spatial cardinal transfer accuracy on the 20 validation cells** ($\mathcal{S}_{\text{val}}$, $1,000$ transitions, validation seed stream `seed + 1000`).

```
+=================================================================================================================================+
| PRIMARY ENDPOINT: HELD-OUT SPATIAL CARDINAL TRANSFER ACCURACY (%)                                                               |
+=================================================================================================================================+
| Experimental Condition       | Seed 42  | Seed 123 | Seed 456 | Mean ± SD (N=3)   | Benchmark (98%) | Benchmark Status     |
|:-----------------------------|:---------|:---------|:---------|:------------------|:----------------|:---------------------|
| **C1 (N=2,500, S=1,000)**    | 85.30%   | 70.30%   | 69.50%   | 75.03% ± 8.90%    | 98.00%          | Deficit: -22.97%     |
| **C2 (N=2,500, S=4,000)**    | 83.20%   | 71.40%   | 66.00%   | 73.53% ± 8.80%    | 98.00%          | Deficit: -24.47%     |
| **C3 (N=10,000, S=1,000)**   | 85.80%   | 71.00%   | 80.90%   | 79.23% ± 7.54%    | 98.00%          | Deficit: -18.77%     |
| **C4 (N=10,000, S=4,000)**   | 81.30%   | 73.40%   | 80.50%   | 78.40% ± 4.35%    | 98.00%          | Deficit: -19.60%     |
+=================================================================================================================================+
```

---

## 4. Paired Contrasts & Factorial Analysis

Because $N = 3$, all contrasts are evaluated descriptively as paired differences within identical seeds:

```
+=================================================================================================================================+
| DESCRIPTIVE PAIRED CONTRASTS ACROSS EXPERIMENTAL MATRIX                                                                         |
+=================================================================================================================================+
| Contrast Description                       | Formulation           | Seed 42  | Seed 123 | Seed 456 | Mean ± SD                |
|:-------------------------------------------|:----------------------|:---------|:---------|:---------|:-------------------------|
| **Sample Pool Multiplicity at S=1,000**   | $C_3 - C_1$           | +0.50%   | +0.70%   | +11.40%  | **+4.20% ± 6.24%**        |
| **Optimization Exposure at N=2,500**       | $C_2 - C_1$           | -2.10%   | +1.10%   | -3.50%   | **-1.50% ± 2.36%**        |
| **Sample Pool Multiplicity at S=4,000**   | $C_4 - C_2$           | -1.90%   | +2.00%   | +14.50%  | **+4.87% ± 8.57%**        |
| **Optimization Exposure at N=10,000**      | $C_4 - C_3$           | -4.50%   | +2.40%   | -0.40%   | **-0.83% ± 3.47%**        |
| **Factorial Interaction Synergy**          | $(C_4-C_2)-(C_3-C_1)$ | -2.40%   | +1.30%   | +3.10%   | **+0.67% ± 2.80%**        |
+=================================================================================================================================+
```

### Key Quantitative Findings:
1. **Sample Pool Expansion Effect ($N: 2,500 \to 10,000$):**
   - Produced a modest positive shift of $+4.20\% \pm 6.24\%$ at $S=1,000$ and $+4.87\% \pm 8.57\%$ at $S=4,000$.
   - This gain was heavily driven by Seed 456 ($+11.40\%$ in C3 and $+14.50\%$ in C4), whereas Seeds 42 and 123 exhibited negligible gains ($+0.50\%$ and $+0.70\%$).
2. **Extended Optimization Effect ($S: 1,000 \to 4,000$):**
   - Extending optimizer updates by $4\times$ ($1,000 \to 4,000$ steps; $250\text{k}$ presentations) produced slight negative drift: $-1.50\% \pm 2.36\%$ on $N=2,500$ and $-0.83\% \pm 3.47\%$ on $N=10,000$.
   - Optimization exposure did **not** resolve the deficit and showed signs of plateauing/overfitting on the non-linear manifold.
3. **Joint Scaling ($C_4$ vs. $C_1$):**
   - Quadrupling both sample pool size and optimizer steps yielded a mean accuracy of **$78.40\% \pm 4.35\%$**, falling **$19.60\%$ below the $98.0\%$ spatial grounding threshold**.

---

## 5. Secondary Diagnostics Audit

```
+=================================================================================================================================+
| SUMMARY OF SECONDARY DIAGNOSTICS ACROSS CONDITIONS (MEAN ± SD)                                                                  |
+=================================================================================================================================+
| Metric                            | C1 (N=2.5k, S=1k) | C2 (N=2.5k, S=4k) | C3 (N=10k, S=1k)  | C4 (N=10k, S=4k)  | Status     |
|:----------------------------------|:------------------|:------------------|:-------------------|:-------------------|:-----------|
| **Null Stability (Acc_null)**     | 100.00% ± 0.00%   | 100.00% ± 0.00%   | 100.00% ± 0.00%    | 100.00% ± 0.00%    | Saturated  |
| **Mean Latent MSE**               | 9.32 ± 9.91       | 9.31 ± 9.79       | 9.61 ± 10.81       | 9.22 ± 10.10       | Invariant  |
| **Decoder Target Margin**         | 0.50 ± 0.16       | 0.47 ± 0.17       | 0.55 ± 0.13        | 0.54 ± 0.09        | Moderate   |
| **Vertical Directional Accuracy** | 66.49% ± 17.13%   | 66.86% ± 12.80%   | 65.61% ± 15.65%    | 65.67% ± 8.76%     | Depressed  |
| **Horizontal Directional Acc.**   | 84.28% ± 0.77%    | 80.36% ± 3.44%    | 86.79% ± 5.61%     | 87.48% ± 6.85%     | High       |
| **Directional Asymmetry Gap**     | +17.78% ± 17.59%  | +13.50% ± 14.38%  | +21.18% ± 19.18%   | +21.81% ± 15.39%   | Persistent |
| **East Spatial Mean (c >= 5)**    | 73.69% ± 4.60%    | 73.19% ± 4.54%    | 82.13% ± 6.47%     | 83.18% ± 4.39%     | Modest Gain|
| **West Spatial Mean (c < 5)**     | 76.73% ± 15.17%   | 73.88% ± 13.06%   | 75.98% ± 10.74%    | 73.96% ± 6.32%     | Plateaued  |
+=================================================================================================================================+
```

### Counterexample Pockets & Spatial Invariants:
- **Directional Asymmetry:** Across all conditions, vertical moves ($U, D$) consistently underperformed horizontal moves ($L, R$) by $13.50\%\text{--}21.81\%$. Quadrupling data and steps did not eliminate this directional distortion.
- **Center Cell (5, 5) Structural Degradation:**
  - In Seed 456, cell $(5, 5)$ achieved **$33.96\%$** accuracy in baseline C1.
  - Under maximum intervention (C4: $N=10,000, S=4,000$, 254,800 presentations), cell $(5, 5)$ in Seed 456 remained strictly at **$33.96\%$**.
  - Extended data and training exposure provided zero remediation for this local topological defect.
- **Persistent Error Pockets:** Cells $(5, 0)$, $(4, 1)$, and $(1, 9)$ remained consistently in the bottom quartile of spatial transfer across all conditions.

---

## 6. Pre-Registered Outcome Classification & Scientific Interpretation

In accordance with Section 11 of the pre-registration, the observed data fall unambiguously into:

$$\mathbf{Pattern\ D:\ Little\ or\ No\ Improvement}$$

- **Pre-Registered Criteria:** $\text{Acc} \le 80.0\%$ across all conditions, with overall gain falling far short of benchmark threshold.
- **Observed Result:** Maximum condition mean is **$79.23\% \pm 7.54\%$** (C3) and **$78.40\% \pm 4.35\%$** (C4), with an overall deficit of $\sim 20\%$ relative to the $98.0\%$ threshold.

### Epistemic Boundary & Claim Scope:
1. **What E4 Directly Falsifies:**
   - E4 provides strong empirical evidence **against** the hypothesis that the E3 validation deficit was primarily caused by stochastic transition omission or insufficient gradient descent iterations under the tested hyperparameters.
   - Increasing transition presentation density by $4\times$ ($195 \to 796$ draws per unique transition) and optimizer exposure by $4\times$ ($1,000 \to 4,000$ steps) fails to break the $\sim 80\%$ generalization ceiling.
2. **What E4 Supports:**
   - The evidence becomes substantially more consistent with **Hypothesis $H_{\text{struct}}$**: structural metric distortion and non-equivariance of the frozen `StateVAE` representation impose an asymptotic generalization barrier on the FiLM-MLP executor.
3. **What E4 Does NOT Claim (Prohibited Claims):**
   - E4 does **NOT** prove that `StateVAE` non-equivariance is the sole or unique root cause of broader NEO failure.
   - E4 does **NOT** prove that FiLM-MLP is universally incapable of spatial navigation across all continuous latent models.
   - E4 does **NOT** infer population-level distributions beyond the $N=3$ authorized seeds.
   - E4 does **NOT** test downstream program induction (Stage 2 remained unexecuted).

---

## 7. Artifact Manifest & Cryptographic Certification

All artifacts generated by Experiment E4 are preserved exclusively in `reproduction/neo_causal_isolation_v2_1/execution/E4_results/`:

```
+=================================================================================================================================+
| E4 ARTIFACT PROVENANCE & SHA-256 MANIFEST                                                                                       |
+=================================================================================================================================+
| Artifact Path                                           | SHA-256 Digest                                                        |
|:--------------------------------------------------------|:----------------------------------------------------------------------|
| results/E4_FINAL_RESULTS.json                           | 7b324eda463bbffe814b8bd697a2d1118cf2ad297c17e003145934f87ceca5e1     |
| manifests/dataset_provenance.json                       | f2e3f7ee589500504dac7cb563ad0f4c60c534111083fbbaee266f2afd55f646     |
| manifests/artifact_manifest.json                        | 16a73ba526fc8e03e7c858ceba4117865bb49bb8a694931a2b258525e6e87f34     |
| checkpoints/E4_C1_seed42.pt                             | 51bdf8f48f5cc9e9084196d2ef7f741af6f727b858853a566e0b8693384164de     |
| checkpoints/E4_C1_seed123.pt                            | 01ddc69010398d0393b55f9856a6b97255d25cd0ff0c6b04d635b9a9bb4f1a9f     |
| checkpoints/E4_C1_seed456.pt                            | a188f1d4fff441efea529f315eec99ec610d652c72d35e9c7e69102dd46f52ee     |
| checkpoints/E4_C2_seed42.pt                             | 334031c7f634371917d51d6ed8b40b0c82cd6ffac42599951e06a10b5e3b64d6     |
| checkpoints/E4_C2_seed123.pt                            | f7a5368913ae99de7762665981f59336cc4d2911b2445d86211781d97c904687     |
| checkpoints/E4_C2_seed456.pt                            | 42a37ed98db88bedb2194ce06df1b428750b5aab2751ff8259b1ec128e2074de     |
| checkpoints/E4_C3_seed42.pt                             | ac7075634bfc3f90674f66fb2f01b289862b4ba6187073068fcd8bbafe205a33     |
| checkpoints/E4_C3_seed123.pt                            | 2a84e891889076d8ed137747baf6f0cab5bacd80867415971807b5c4bdb0e1a2     |
| checkpoints/E4_C3_seed456.pt                            | af2aa407029975a8cb8092402f9662467c6f20f20f6702023883b8b978dd33f2     |
| checkpoints/E4_C4_seed42.pt                             | 876ff5f0206355c44754961745b935961f1a55f6e7c905defa92f884a1d5c5d5     |
| checkpoints/E4_C4_seed123.pt                            | 08b61523dbcc65d7053e25fbb50dcac6a221fe7708e834a70e65d0c5f5588270     |
| checkpoints/E4_C4_seed456.pt                            | fae7e8f57be323a0820cd75f49483100c92fb0d77f6823b9eb7a5e44b8ae750f     |
+=================================================================================================================================+
```

---

## 8. Final Governance Transition

```
================================================================================
EXPERIMENT E4 STATUS:
E4 = EXECUTION COMPLETE
INTERACT = AWAITING READ-ONLY POST-EXECUTION FORENSIC AUDIT
================================================================================
```
No further code changes, executions, or parameter tuning are permitted. All artifacts are sealed and ready for independent post-execution audit.
