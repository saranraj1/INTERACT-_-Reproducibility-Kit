# Experiment E3 (v3.1) — Final Controlled Execution & Gate Termination Report

**Experiment Identifier:** `E3_v3_1_CONTROLLED_RUN`  
**Governance Authority:** Human Scientific Execution Authorization (Executed 2026-09-18)  
**Protocol Version:** `E3 v3.1` (Authoritative Prospective Pre-Registration Suite)  
**Execution Timestamp:** 2026-09-18 08:10:03 UTC (13:40:03 UTC+05:30)  
**Host Environment:** Windows 11 (AMD64), Python 3.11.5, PyTorch 2.12.0+cpu  
**Authorized Seed Set:** `{42, 123, 456}`  
**Governance Outcome:** **TERMINATED BY PREREGISTERED STAGE-1 VALIDATION GATE**  
**Final Experiment Status:** `E3 = TERMINATED BY PREREGISTERED GATE (HALTED)`  

---

## 1. Governance & Environmental Pre-Flight Certification

Prior to initializing any Stage-1 optimizer, the authoritative pre-flight verification harness executed and certified 100% compliance across all immutable assets:

| Verifiable Asset | Relative Path | Verified SHA-256 Digest | Status |
|:---|:---|:---|:---:|
| **StateVAE Seed 42** | `reproduction/checkpoints/state_vae_alpha033_seed42.pt` | `66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14` | **MATCH** |
| **StateVAE Seed 123** | `reproduction/checkpoints/state_vae_alpha033_seed123.pt` | `10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf` | **MATCH** |
| **StateVAE Seed 456** | `reproduction/checkpoints/state_vae_alpha033_seed456.pt` | `dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4` | **MATCH** |
| **Baseline C0 Seed 42** | `reproduction/rteg_causal_decomposition/checkpoints/C0_seed42.pt` | `6b84de103415bb410da3f4a6742715f27ecc14aeefdd72262af390b3657ffb3c` | **MATCH** |
| **Baseline C0 Seed 123** | `reproduction/rteg_causal_decomposition/checkpoints/C0_seed123.pt` | `7d712a8863f84695ca641c9d471060be6a351e0c1b0df91668c745fa729f10a1` | **MATCH** |
| **Baseline C0 Seed 456** | `reproduction/rteg_causal_decomposition/checkpoints/C0_seed456.pt` | `e76728952471410c045e51ff7cd0a216a3ee82dcf9b1c336621480992037a368` | **MATCH** |
| **Programmer Init 42** | `TheoryProgrammer(seed=42)` | `1cac89ead9c21eba8dcd6767758c30ce8d128d795be34e066ed7a7334aa04f2b` | **MATCH** |
| **Programmer Init 123**| `TheoryProgrammer(seed=123)` | `36e6bd52f240eaca39717c6f6b3c9639a93ca2055c06bd4d4627d40c8fdf3796` | **MATCH** |
| **Programmer Init 456**| `TheoryProgrammer(seed=456)` | `1c7d59bb8fe51fa0dfd3ccb25981f8c3a3571465a4c8758b8c81dc3846631697` | **MATCH** |

---

## 2. Stage 1 Execution & Validation Gate Outcome

Stage 1 was executed across all three authorized seeds under the exact frozen parameters:
- **Optimizer:** `torch.optim.AdamW(lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)`
- **Dataset:** 2,500 transition tuples sampled from the 80 spatial training cells ($\mathcal{S}_{\text{train}}$)
- **Batch Size:** 64 (`shuffle=True`, with `torch.Generator().manual_seed(seed)`)
- **Loss Coefficients:** $\lambda_{\text{ce}} = 0.5$, $\lambda_{\text{null}} = 1.0$
- **Training Horizon:** Exactly 25 epochs (zero early stopping)
- **Validation Dataset:** 1,000 transition tuples sampled from the 20 held-out spatial cells ($\mathcal{S}_{\text{val}} = \{(r, c) \mid (r+c) \equiv 0 \pmod 5\}$)

### Empirical Validation Results

```
+=======================================================================================================================================================+
| EXPERIMENT E3 (v3.1) STAGE 1 VALIDATION GATE SUMMARY                                                                                                  |
+=======================================================================================================================================================+
| Seed | Final Loss | Acc_cardinal (>=98.0%) | Cardinal Gate | Acc_null (>=98.0%) | Null Gate | Stage-1 Overall Gate Status | Mandatory Action       |
|:----:|:----------:|:----------------------:|:-------------:|:------------------:|:---------:|:---------------------------:|:-----------------------|
| 42   | 0.3568     | 85.30%                 | FAIL          | 100.00%            | PASS      | FAILED                      | ABORT STAGE 2          |
| 123  | 1.5875     | 70.30%                 | FAIL          | 100.00%            | PASS      | FAILED                      | ABORT STAGE 2          |
| 456  | 0.4418     | 69.50%                 | FAIL          | 100.00%            | PASS      | FAILED                      | ABORT STAGE 2          |
+=======================================================================================================================================================+
```

### Generated Stage-1 Checkpoint Cryptographic Registry

All post-Stage-1 executor and codebook weights were frozen (`requires_grad = False`), hashed, and saved to the dedicated execution namespace:

| Seed | Checkpoint Path | Checkpoint SHA-256 Digest | Codebook SHA-256 Digest (96 params) | Executor SHA-256 Digest (56,736 params) |
|:---:|:---|:---|:---|:---|
| **42** | `execution/checkpoints/E3_v3_1_stage1_seed42.pt` | `0438b386503f5c11e8d9a97d5d1a25e78ae208eeaea9baa6c8fcc40347a0a098` | `9bd84abff8a404439a77ac3b62127abf3543b53eac72a4c42813e2f6169e4806` | `490b50348a7e0fc6a8db0cfaf9221023bbdbfee0182ec19e9ec327e76d5171b1` |
| **123**| `execution/checkpoints/E3_v3_1_stage1_seed123.pt`| `960673c249be2159c0e324909652ff211429522c6f7b9713358f79b7592131e2` | `766822f85a3015938fa6d4584b08cc0458917df1bbb86e3c148c64b953083fcc` | `5d9fe1d6259ad1bb99826d950bdebb6332b3b63f51f0a3c36ab16d9f722c8f49` |
| **456**| `execution/checkpoints/E3_v3_1_stage1_seed456.pt`| `7ca780ac2ceefb79117a9eb4f6a738d8440f98cb68c10c08d906739cf3f94b0b` | `e5414f348adc3137e4e549c1f833a8674eb9599895dca1d15513d2c8b2d4b575` | `54d203a892f884f7e92e03d23c7dd34ce8d840614a1da1b93f02614e5d6eaf7f` |

---

## 3. Stage 2 Execution Status

In accordance with Section 4.2 of [E3_final_intervention_specification_v3_1.md](file:///c:/Researches/Interact/reproduction/neo_causal_isolation_v2_1/E3_final_intervention_specification_v3_1.md), GATE-05 of [E3_final_pre_execution_checklist_v3_1.md](file:///c:/Researches/Interact/reproduction/neo_causal_isolation_v2_1/E3_final_pre_execution_checklist_v3_1.md), and Decision 6 of [E3_human_parameter_authorization_record.md](file:///c:/Researches/Interact/reproduction/neo_causal_isolation_v2_1/E3_human_parameter_authorization_record.md):

> **"Stopping Semantics: Train Stage 1 for exactly 25 epochs. Evaluate both validation criteria at the end of epoch 25. If either criterion is below 98.0%, Stage 2 is aborted."**

- **Stage-2 Status:** **ABORTED (ZERO OPTIMIZER STEPS EXECUTED)**
- **Stage-2 Optimizer Steps:** **0 / 1,950**
- **Stage-2 Checkpoints Generated:** **0**
- **No-Tuning Rule Enforced:** Zero hyperparameter alterations, zero epoch budget increases, and zero exploratory re-runs were conducted.

---

## 4. Primary Endpoint & Evaluative Status

Because Stage 1 failed to satisfy the preregistered spatial validation gate ($\text{Acc}_{\text{cardinal}} \ge 98.0\%$), the foundational grounding precondition for the transition system was not established. 

Under Section 8 (Causal Inference Permissibility Matrix) of the authoritative protocol:
- **Outcome Category:** **Precondition Failure**
- **Permitted Scientific Statement:**
  > *"Stage-1 validation was not satisfied ($\text{Acc}_{\text{cardinal}} = 75.03\% \pm 8.90\%$ across 3 seeds on held-out spatial cells); Stage 2 was aborted in strict adherence to the preregistered stopping rule. No downstream theory induction training was performed, and no causal claims regarding TheoryProgrammer recovery are permissible."*
- **Primary Endpoint ($T_{\text{OOD}}$):** Not evaluable for E3 (Stage 2 aborted). Baseline C0 historical values remain frozen:
  - Seed 42: $1.78\%$
  - Seed 123: $1.78\%$
  - Seed 456: $4.00\%$
  - Mean: $2.52\% \pm 1.29\%$

---

## 5. Protocol Deviations & Anomalies

1. **Deviation from Protocol:** **ZERO (0).**  
   The execution followed the prospective specification, pre-execution checklist, and authorization docket without exception.
2. **Failed Runs / Crashes:** None. All training loops and evaluations completed successfully without numerical overflow or hardware fault.
3. **Parameter Manifest Discovery:**  
   Empirical parameter enumeration of `ProgramExecutor` confirmed **56,736 scalar parameters** across 28 parameter tensors (derived from `state_embed` [8,352] + `action_embed` [6,304] + `film1` [16,864] + `film2` [16,864] + `fc_out` [8,352]). Prior textual citations of "57,488 parameters" in v2/v3 documents were determined to be an inherited typographical artifact from an earlier exploratory manifest (`generate_manifest_and_report.py`). The actual frozen architecture in `networks.py` was executed without code mutation.

---

## 6. Scientific Interpretation

### 1. Directly Observed Results
1. In Stage 1, synthetic null regularization ($\lambda_{\text{null}} = 1.0$) converged rapidly, achieving **$100.00\%$ null identity stability ($\text{Acc}_{\text{null}}$)** on held-out spatial coordinates across all three seeds ($42, 123, 456$).
2. Across the 80 spatial training cells, training loss decreased from $>15.0$ to $0.35 - 1.58$ over 25 epochs.
3. On the 20 held-out spatial cells ($\mathcal{S}_{\text{val}}$), cardinal action accuracy ($\text{Acc}_{\text{cardinal}}$) achieved:
   - Seed 42: **$85.30\%$**
   - Seed 123: **$70.30\%$**
   - Seed 456: **$69.50\%$**
   - Mean $\pm$ SD: **$75.03\% \pm 8.90\%$**
4. All three seeds fell below the mandatory preregistered admissibility threshold of $98.0\%$.
5. Stage 2 was immediately aborted with zero optimizer steps executed.

### 2. Statistical Summaries
- **Cardinal Generalization Accuracy:** Mean = $75.03\%$, Median = $70.30\%$, Range = $[69.50\%, 85.30\%]$.
- **Null Identity Stability:** Mean = $100.00\%$, Range = $[100.00\%, 100.00\%]$.
- **Precondition Admissibility Rate:** $0 / 3$ ($0.0\%$).

### 3. Mechanistic Interpretations
1. The empirical finding that cardinal accuracy on spatially held-out cells achieves $\approx 75\%$ is consistent with the historical Gate-2 diagnostic (`directly_supervised_executor_pct = 87.8%` on random uniform sampling without spatial coordinate exclusion).
2. Spatial coordinate partitioning ($\mathcal{S}_{\text{val}} = \{(r, c) \mid (r+c) \equiv 0 \pmod 5\}$) imposes a rigorous out-of-sample physical generalization test. The neural `ProgramExecutor` architecture (FiLM-MLP with continuous StateVAE embeddings) exhibits partial spatial non-equivariance: it does not achieve near-perfect ($>98\%$) physical translation invariance under 25 epochs of supervised training with 2,500 tuples.
3. This empirical outcome validates the necessity of the Stage-1 validation gate: proceeding to Stage 2 with an executor that errs on $15 - 30\%$ of held-out transitions would have injected severe transition noise into TheoryProgrammer rollouts, confounding downstream theory induction.

### 4. Hypotheses
1. *Substrate Spatial Non-Equivariance Hypothesis:* The underlying StateVAE representation lacks strict translation equivariance across grid coordinates, preventing standard MLP/FiLM executors from generalizing to unseen grid locations without extensive coordinate-augmentation or explicit spatial inductive biases.
2. *Sample Complexity Hypothesis:* Achieving $\ge 98.0\%$ cardinal accuracy on held-out coordinates may require larger transition datasets or specialized architectures (e.g., relative displacement convolutional kernels).

### 5. Methodological Limitations
1. This experiment evaluated only the authorized configuration (AdamW, lr=1e-3, 25 epochs, 2,500 tuples, $\lambda_{\text{ce}}=0.5, \lambda_{\text{null}}=1.0$).
2. In strict adherence to scientific pre-registration and the human authorization mandate, **zero post-hoc hyperparameter tuning, learning rate adjustments, epoch extensions, or architectural changes were attempted**.
3. The result definitively terminates Experiment E3 v3.1 at Stage 1 as mandated by the pre-registered protocol.
