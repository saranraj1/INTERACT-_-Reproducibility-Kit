# Experiment E4 (v1.2): Minimal Causal Intervention Pre-Registration
## Sample Multiplicity and Optimization Exposure Control for Frozen-Latent Spatial Grounding

**Document Identifier:** `INTERACT-E4-PREREGISTRATION-V1.2-FROZEN`  
**Governance Authority:** Prospective Pre-Registration (Scientifically Calibrated Specification)  
**Historical Evidence Base:** Frozen Post-E3 Forensic Audits & Execution Checkpoints  
**Namespace:** `reproduction/neo_causal_isolation_v2_1/`  
**Status:** **PROSPECTIVE DESIGN ONLY — ZERO EXECUTION AUTHORIZED**  
**Project Operational State:** **INTERACT STRICTLY HALTED**  

---

> [!IMPORTANT]
> ### GOVERNANCE & PROSPECTIVE IMMUTABILITY NOTICE
> This document specifies a prospective, read-only experimental pre-registration for **Experiment E4 (v1.1)**.  
> **NO TRAINING IS AUTHORIZED. NO EVALUATION IS AUTHORIZED. NO CODE MODIFICATION IS AUTHORIZED. NO CHECKPOINT CREATION IS AUTHORIZED. NO DATASET MODIFICATION IS AUTHORIZED.**  
> INTERACT remains in a state of **STRICT SCIENTIFIC HALT**. Execution of any portion of this protocol requires separate, explicit **Human Scientific Authorization**.

---

## 1. Scientific Motivation & Problem Statement

In Experiment E3 (v3.1), Stage 1 was designed to establish spatial grounding of the 6-token discrete vocabulary ($z_0..z_5$) on the frozen continuous latent space of `StateVAE` ($\alpha=0.33$) across an 80-cell training partition ($\mathcal{S}_{\text{train}}$), before downstream program induction (Stage 2). Stage 1 terminated at the pre-registered spatial validation gate because the held-out cardinal spatial transfer accuracy on the 20 held-out cells ($\mathcal{S}_{\text{val}}$) reached only:
$$\text{Acc}_{\text{cardinal}} = 75.03\% \pm 8.90\% \quad (\text{Seed 42: } 85.30\%, \text{ Seed 123: } 70.30\%, \text{ Seed 456: } 69.50\%),$$
falling well short of the pre-registered threshold ($\ge 98.0\%$). Conversely, synthetic null transition stability ($\text{Acc}_{\text{null}}$) reached $100.00\%$ across all three seeds.

Following this gate termination, two competing scientific hypotheses emerged to explain the $75.03\%$ deficit:

1. **Hypothesis $H_{\text{exposure}}$ (Sample Multiplicity / Optimization Exposure Limitation):**  
   The FiLM-MLP executor ($56,736$ parameters) was trained on a sample pool of $2,500$ transition tuples for $25$ epochs ($1,000$ optimizer steps). Because the pre-trained `StateVAE` manifold is non-linear and exhibits severe latent metric distortion (mean pairwise cosine similarity of same-action displacement vectors is $\approx 0.00$), learning generalizable transition functions over this manifold may require higher presentation density and/or extended optimizer-step exposure. Under this hypothesis, increasing sample multiplicity and training exposure will materially reduce the spatial-transfer deficit.

2. **Hypothesis $H_{\text{struct}}$ (Structural Representation / Architectural Limitation):**  
   The deficit is fundamentally rooted in the mathematical structure of the representation or executor. The `StateVAE` encoder maps grid coordinates to a continuous space where spatial translations do not correspond to consistent vector displacements ($\text{CV}_{\text{norm}} \approx 0.33\text{--}0.41$; pairwise cosine similarity spans $[-0.99, +0.99]$), and the FiLM-conditioned MLP lacks inductive translation equivariance. Under this hypothesis, providing additional presentation density on $\mathcal{S}_{\text{train}}$ will reach an asymptotic ceiling well below the $98\%$ threshold because the executor cannot extrapolate consistent directional operations to held-out coordinates regardless of training density on the training cells.

The purpose of **Experiment E4** is to design a **minimal causal intervention** that directly evaluates the explanatory power of sample multiplicity and optimizer exposure while holding every other dimension of the system strictly invariant.

---

## 2. The Exact Unresolved Scientific Question

The exact, calibrated scientific question pre-registered for Experiment E4 is:

> **"Does increasing sample multiplicity over the finite 320-transition training support and/or increasing optimizer-step exposure materially improve held-out spatial transfer on the frozen StateVAE representation and fixed FiLM-MLP executor?"**

### Epistemic Boundary (What E4 Does NOT Determine):
- E4 does **NOT** determine whether `StateVAE` non-equivariance is the unique or primary root cause of overall NEO failure.
- E4 does **NOT** determine whether `ProgramExecutor` (FiLM-MLP) is universally insufficient for continuous spatial navigation.
- E4 does **NOT** determine whether continuous latent representations are generally unsuitable for neurosymbolic program execution.
- E4 does **NOT** determine whether downstream `TheoryProgrammer` induction can be rescued (Stage 2 is not executed in E4).
- E4 does **NOT** determine whether Native OTIB out-of-distribution (OOD) compositional transfer improves.

---

## 3. Frozen E3 Baseline Specifications

Experiment E4 is defined as a minimal perturbation relative to the frozen Stage 1 of Experiment E3 (v3.1). All baseline parameters are verified against the authoritative execution record ([`E3_v3_1_FINAL_EXPERIMENT_REPORT.md`](file:///c:/Researches/Interact/reproduction/neo_causal_isolation_v2_1/execution/results/E3_v3_1_FINAL_EXPERIMENT_REPORT.md)):

```
+=======================================================================================================================+
| EXPERIMENT E3 (v3.1) STAGE-1 FROZEN BASELINE SPECIFICATION MATRIX                                                     |
+=======================================================================================================================+
| Parameter / Dimension           | Exact Frozen Baseline Value               | Provenance & Verification Source         |
|:--------------------------------|:------------------------------------------|:-----------------------------------------|
| Authorized Seeds                | {42, 123, 456} (N = 3)                    | Authorized Seed Set                      |
| StateVAE Checkpoints (Frozen)   | Seed 42:  66cc8bc25e5caaeb791edef8...     | reproduction/checkpoints/                |
|                                 | Seed 123: 10fc9d708a9d3bc29de70c3e...     | state_vae_alpha033_seed*.pt              |
|                                 | Seed 456: dca1f1643ca53a55165932d0...     | (512,641 parameters each; frozen)        |
| Spatial Grid Geometry           | 10 x 10 GridWorld (100 discrete states)   | reproduction/src/data/gridworld.py       |
| Spatial Partition Split         | 80-cell train (S_train), 20-cell val      | S_val = {(r, c) | (r+c) = 0 mod 5}        |
| Executor Architecture           | ProgramExecutor (FiLM-MLP)                | reproduction/src/interact2/networks.py   |
| Executor Executed Parameters    | 56,736 scalar parameters (28 tensors)     | Post-execution forensic audit verified   |
| Codebook Architecture           | VectorQuantizer (M = 6, d = 16)           | reproduction/src/interact2/networks.py   |
| Codebook Parameters             | 96 scalar parameters (1 tensor: 6 x 16)   | Post-execution forensic audit verified   |
| Action Interface Mapping        | pi: {U->0, D->1, L->2, R->3, N->4, N->5}  | PRIM_TO_TOKEN canonical injection        |
| Synthetic Null Supervision      | z4, z5 mapped to identity (zero-disp)     | E3 v3.1 synthetic null protocol          |
| Stage-1 Loss Formulation        | L = L_mse + 0.5 * L_ce + 1.0 * L_null     | E3 v3.1 Stage-1 loss definition          |
| Optimization Algorithm         | AdamW                                     | torch.optim.AdamW                        |
| Optimizer Hyperparameters       | lr = 1e-3, beta1 = 0.9, beta2 = 0.999     | Authorized optimization docket           |
| Weight Decay                    | 1e-4                                      | Authorized optimization docket           |
| Mini-Batch Size                 | 64 (shuffle = True, drop_last = False)    | Preserves exact E3 Stage-1 DataLoader semantics |
| Baseline Training Horizon       | Exactly 25 epochs (zero early stopping)   | E3 v3.1 Stopping Semantics               |
| Baseline Training Tuples (N)    | 2,500 tuples sampled from S_train         | Stage1TransitionDataset(num_tuples=2500)  |
| Validation Dataset Size         | 1,000 tuples sampled from S_val           | Stage1TransitionDataset(num_tuples=1000)  |
| Baseline Validation Accuracy    | Cardinal: 75.03% +- 8.90%; Null: 100.0%   | Terminated at Gate (Stage 2 aborted)      |
| Pre-Registered Gate Criteria    | Acc_cardinal >= 98.0% AND Acc_null >= 98% | GATE-05 Precondition Threshold           |
+=======================================================================================================================+
```

---

## 4. The E4 Manipulation: Independent Variable & Scaling Ladder

### 4.1 Single Independent Variable
The **sole scientific independent variable** in Experiment E4 is:
$$\mathcal{V}_{\text{IV}} = \textbf{Sample Multiplicity and Optimization Exposure over a Finite Transition Support}.$$

*(Terminology Note: We strictly avoid the term "data coverage scaling" because the physical transition support is finite and fixed at 320 tuples).*

### 4.2 Prohibited Simultaneous Variations
To maintain strict single-factor causal isolation, the following dimensions are **STRICTLY HELD INVARIANT**:
- $\times$ **NO** modification to `StateVAE` representation, checkpoint weights, or latent dimension ($d=32$).
- $\times$ **NO** modification to `ProgramExecutor` architecture (FiLM-MLP; $56,736$ parameters).
- $\times$ **NO** modification to codebook structure ($M=6, d=16; 96$ parameters).
- $\times$ **NO** modification to token semantic mapping ($\pi: \{U\mapsto 0, D\mapsto 1, L\mapsto 2, R\mapsto 3, N\mapsto 4, N\mapsto 5\}$).
- $\times$ **NO** modification to optimizer algorithm (`AdamW`), learning rate ($10^{-3}$), betas ($(0.9, 0.999)$), or weight decay ($10^{-4}$).
- $\times$ **NO** modification to loss weights ($\lambda_{\text{ce}} = 0.5, \lambda_{\text{null}} = 1.0$).
- $\times$ **NO** modification to spatial coordinate split ($\mathcal{S}_{\text{train}}$ vs. $\mathcal{S}_{\text{val}}$).
- $\times$ **NO** modification to the validation dataset structure ($1,000$ tuples sampled from $\mathcal{S}_{\text{val}}$ with seed offset $+1000$).
- $\times$ **NO** modification to evaluation metric or primary endpoint calculation.

### 4.3 Prospective Sample Multiplicity Ladder
The prospective scaling ladder defines three discrete sample pool sizes on $\mathcal{S}_{\text{train}}$:

1. **Level 1 (Baseline Control):**  
   $N_1 = 2,500$ transition tuples ($\mathbb{E}[\text{multiplicity}] = 7.81$ draws per unique transition; exact E3 Stage 1 size).
2. **Level 2 (Intermediate Scaling):**  
   $N_2 = 5,000$ transition tuples ($\mathbb{E}[\text{multiplicity}] = 15.625$ draws per unique transition).
3. **Level 3 (High Scaling):**  
   $N_3 = 10,000$ transition tuples ($\mathbb{E}[\text{multiplicity}] = 31.25$ draws per unique transition).

> **Trade-off Specification:**
> - **2-level design ($N \in \{2,500, 10,000\}$):** Identifies the endpoint contrast between baseline and high empirical pool size, but cannot detect response curvature.
> - **3-level design ($N \in \{2,500, 5,000, 10,000\}$):** Adds information about non-linear response and diminishing returns across sample pool expansion, but increases total computational cost.
> - The decision to include or exclude $N=5,000$ remains strictly unresolved and subject to Human Scientific Authorization.

---

## 5. Sampling & Combinatorial Coverage Analysis

### 5.1 Combinatorial Structure of GridWorld Dynamics
In the $10 \times 10$ deterministic GridWorld environment with clamp boundary physics:
- **Total spatial cells in training partition:** $|\mathcal{S}_{\text{train}}| = 80$.
- **Native cardinal actions:** $\mathcal{A} = \{U, D, L, R\}$ ($|\mathcal{A}| = 4$).
- **Deterministic state transitions:** For any state $(r, c)$ and action $a$, the next state $(r', c') = \text{step}((r, c), a)$ is uniquely determined by clamp physics:
  - $U: (r, c) \mapsto (\max(0, r-1), c)$
  - $D: (r, c) \mapsto (\min(9, r+1), c)$
  - $L: (r, c) \mapsto (r, \max(0, c-1))$
  - $R: (r, c) \mapsto (r, \min(9, c+1))$

Therefore, the complete combinatorial universe of valid single-step training transitions is:
$$\mathcal{T}_{\text{train}} = \{ (r, c, a, r', c') \mid (r, c) \in \mathcal{S}_{\text{train}}, a \in \{U, D, L, R\} \}.$$
The cardinality of this transition support is **EXACTLY**:
$$|\mathcal{T}_{\text{train}}| = 80 \times 4 = \mathbf{320} \text{ unique transition tuples}.$$

### 5.2 Transition Breakdown: Displacement vs. Boundary Clamping
Among the $320$ unique valid transitions on $\mathcal{S}_{\text{train}}$:
- **Boundary Clamping Transitions:** Transitions where $(r', c') = (r, c)$ due to wall collisions.
  - Row $r = 0$ (Top edge, action $U$): 8 training cells $\times 1 = 8$ tuples.
  - Row $r = 9$ (Bottom edge, action $D$): 8 training cells $\times 1 = 8$ tuples.
  - Col $c = 0$ (Left edge, action $L$): 8 training cells $\times 1 = 8$ tuples.
  - Col $c = 9$ (Right edge, action $R$): 8 training cells $\times 1 = 8$ tuples.
  - **Total boundary clamp transitions:** exactly **$32$ unique tuples** ($10.00\%$).
- **Physical Displacement Transitions:** Transitions where $(r', c') \ne (r, c)$.
  - **Total displacement transitions:** $320 - 32 =$ **$288$ unique tuples** ($90.00\%$).

### 5.3 Mathematical Occupancy Audit: Expectation vs. Realization

Under uniform random sampling with replacement from the 80 cells and 4 actions ($M = 320$):

```
+=======================================================================================================================+
| RIGOROUS OCCUPANCY COMPARISON TABLE ACROSS PROPOSED SCALING LADDER                                                    |
+=======================================================================================================================+
| Metric / Property                           | Level 1 (2,500 tuples)    | Level 2 (5,000 tuples)   | Level 3 (10,000 tuples)  |
|:--------------------------------------------|:--------------------------|:-------------------------|:-------------------------|
| Total Sampled Tuples (N)                    | 2,500                     | 5,000                    | 10,000                   |
| Total Unique Valid Transitions in Universe  | 320                       | 320                      | 320                      |
| Expected Draws per Unique Transition (N/M)  | 2500 / 320 = 7.8125       | 5000 / 320 = 15.625      | 10000 / 320 = 31.25      |
| P(specific transition unseen) P(X_j = 0)    | (319/320)^2500 = 0.03997% | (319/320)^5000 = 0.0000% | (319/320)^10000 = 0.0000%|
| Expected Unseen Transitions E[K_unseen]     | 320 * P = 0.12791 tuples  | 320 * P = 0.00005 tuples | 320 * P < 1e-11 tuples   |
| Expected Observed Transitions E[K_seen]     | 319.872 (99.960%)         | 319.9999 (99.99998%)     | 320.0000 (>99.9999% expected) |
| P(at least one transition missing)          | 12.03% (Inclusion-Excl.)  | 0.0051%                  | < 10^-11                 |
| P(all 320 transitions observed)             | 87.97%                    | 99.9949%                 | >99.9999% (rounded)*     |
| Does Scaling Provide New Spatial Tuples?    | NO (Universe is 320)      | NO (Universe is 320)     | NO (Universe is 320)     |
| Nature of Scaling                           | Baseline sampling density | 2x sampling multiplicity | 4x sampling multiplicity |
+=======================================================================================================================+
*Exact probability: P = 1 - 2.55 x 10^-14.
```

### 5.4 Empirical E3 Realization vs. Theoretical Expectation
- **Expectation:** The value $99.960\%$ represents the **marginal expected coverage** across random draws. It is **NOT** a deterministic realized property of every dataset.
- **Empirical E3 Realization:** Across the authorized historical E3 Stage 1 seeds:
  - **Seed 42:** Observed **$320 / 320$** ($100.00\%$, 0 missing). Tuple counts: $\min=1, \max=16$.
  - **Seed 123:** Observed **$319 / 320$** ($99.69\%$, 1 missing: `(5, 2, 'U', 4, 2)`). Tuple counts: $\min=0, \max=17$.
  - **Seed 456:** Observed **$319 / 320$** ($99.69\%$, 1 missing: `(4, 5, 'R', 4, 6)`). Tuple counts: $\min=0, \max=19$.
- **Guarantee Clarification:** Random sampling at $N=10,000$ yields an overwhelmingly high probability ($> 99.9999\%$) of observing all 320 transitions. However, a strict mathematical **guarantee** of $100\%$ transition support is valid **ONLY** when using an explicitly constructed balanced dataset that contains every one of the 320 transitions by design.

---

## 6. Training-Exposure Confound Control & Factorial Audit

### 6.1 The Fundamental Confound
A naive scaling experiment that simply increases dataset size $N$ while fixing epochs at $E=25$ introduces a major experimental confound:
$$\text{Higher Multiplicity } (N \uparrow) + \text{ Fixed Epochs } (E=25) \implies \text{More Optimizer Steps } (S \uparrow).$$
At batch size $B=64$ with `drop_last=False` (preserving historical E3 Stage-1 DataLoader semantics):
- $N=2,500 \implies \lceil 2500/64 \rceil = 40$ batches per pass ($39$ full batches of $64$ samples $+ 1$ partial batch of $4$ samples). Across $25$ complete passes $= \mathbf{1,000} \text{ steps}$.
- $N=10,000 \implies \lceil 10000/64 \rceil = 157$ batches per pass ($156$ full batches of $64$ samples $+ 1$ partial batch of $16$ samples). At $25$ complete passes $= \mathbf{3,925} \approx \mathbf{4,000} \text{ steps}$.

#### Execution Semantics: Exact Step-Counting & DataLoader Invariant
To eliminate implementation ambiguity and maintain exact parity with historical Experiment E3, E4 DataLoader instances explicitly operate under `drop_last=False` (`batch_size=64`, `shuffle=True`).

Furthermore, E4 execution is explicitly governed by the **global optimizer step count** and **NOT** by integer epoch termination.

Training loops must adhere strictly to the following step-counting semantics:
```python
step_count = 0

while step_count < target_steps:
    for batch in dataloader:
        # forward pass
        # backward pass
        optimizer.step()
        step_count += 1

        if step_count >= target_steps:
            break
```

**Required Optimizer Step Targets & Exact Sample Presentation Accounting:**
- **C1 ($N=2,500, S=1,000$):** Exactly $1,000$ optimizer updates. Exactly $25.000$ DataLoader passes ($1,000 / 40$). Exact sample presentations: $25 \times 2,500 = \mathbf{62,500}$ instances ($195.3125$ presentations per 320-transition support).
- **C2 ($N=2,500, S=4,000$):** Exactly $4,000$ optimizer updates. Exactly $100.000$ DataLoader passes ($4,000 / 40$). Exact sample presentations: $100 \times 2,500 = \mathbf{250,000}$ instances ($781.25$ presentations per 320-transition support).
- **C3 ($N=10,000, S=1,000$):** Exactly $1,000$ optimizer updates. Exactly $6.3694268...$ DataLoader passes ($1,000 / 157 = 6$ complete passes + $58$ full batches of 64). Exact sample presentations: $6 \times 10,000 + 58 \times 64 = \mathbf{63,712}$ instances ($199.10$ presentations per 320-transition support).
- **C4 ($N=10,000, S=4,000$):** Exactly $4,000$ optimizer updates. Exactly $25.4777070...$ DataLoader passes ($4,000 / 157 = 25$ complete passes + $75$ full batches of 64). Exact sample presentations: $25 \times 10,000 + 75 \times 64 = \mathbf{254,800}$ instances ($796.25$ presentations per 320-transition support).

DataLoader pass counts are descriptive equivalents only ($P = S / \lceil N/B \rceil$). Fractional DataLoader pass values ($C_3 \approx 6.369$, $C_4 \approx 25.478$) have zero termination authority.

### 6.2 Pre-Registered $2 \times 2$ Factorial Causal Control (Option C)
To cleanly separate sample-pool multiplicity from optimizer exposure, E4 pre-registers a $2 \times 2$ factorial causal control matrix:

- **Factor 1:** Sample-Pool Size / Empirical Multiplicity Distribution ($N \in \{2,500, 10,000\}$). *(Do NOT call Factor 1 "novel data coverage").*
- **Factor 2:** Optimizer-Step Exposure ($S \in \{1,000, 4,000\}$).

```
+=================================================================================================================================+
| EXACT DECONSTRUCTION OF FACTORIAL CELLS (BATCH SIZE B = 64, drop_last = False)                                                  |
+=================================================================================================================================+
| Condition | Dataset Pool (N) | Optimizer Steps (S) | DataLoader Passes | Exact Presentations | Pres. per 320 Tuple | Interpretation & Contrasts                          |
|:----------|:-----------------|:--------------------|:------------------|:--------------------|:--------------------|:----------------------------------------------------|
| **C1**    | 2,500 tuples     | 1,000 steps         | 25.000 passes     | 62,500 instances    | 195.3125 pres.      | **Baseline Control:** Exact E3 Stage 1 reproduction |
| **C2**    | 2,500 tuples     | 4,000 steps         | 100.000 passes    | 250,000 instances   | 781.25 pres.        | **Optimization Exposure Control:** 4x updates on N1|
| **C3**    | 10,000 tuples    | 1,000 steps         | 6.369 passes      | 63,712 instances    | 199.10 pres.        | **Multiplicity Control:** 4x pool size, fixed steps |
| **C4**    | 10,000 tuples    | 4,000 steps         | 25.478 passes     | 254,800 instances   | 796.25 pres.        | **Joint Scaling:** 4x pool size AND 4x updates      |
+=================================================================================================================================+
```

### 6.3 What Each Factorial Contrast Identifies
- **$C_3 - C_1$ (Effect of Enlarging Empirical Training Pool at Fixed Steps):** Evaluates the effect of enlarging the empirical training pool from N=2,500 to N=10,000 under the preregistered sampling mechanism, holding optimizer-step exposure fixed at S=1,000.
- **$C_2 - C_1$ (Effect of Changing Optimizer Steps at Baseline Pool):** Evaluates the effect of changing optimizer-step exposure from S=1,000 to S=4,000 within the baseline empirical training pool ($N=2,500$).
- **$C_4 - C_2$ (Effect of Enlarging Empirical Training Pool at High Steps):** Evaluates the effect of enlarging the empirical training pool from N=2,500 to N=10,000 when the network is trained under extended optimizer-step exposure ($S=4,000$).
- **$C_4 - C_3$ (Effect of Changing Optimizer Steps at High Empirical Pool):** Evaluates the effect of changing optimizer-step exposure from S=1,000 to S=4,000 within the enlarged empirical training pool ($N=10,000$).
- **$(C_4 - C_2) - (C_3 - C_1)$ (Factorial Interaction):** Tests for interaction between empirical sample-pool size / multiplicity distribution and optimizer-step exposure.

### 6.4 Calibrated Scope of Factorial Identification
The $2 \times 2$ factorial does **not** identify every possible cause of Stage-1 failure.  
**Its exact scientific scope is:**
> *"Identifies the contribution of sample-pool multiplicity and optimizer-step exposure within the frozen 320-transition support and fixed executor configuration."*

### 6.5 Calibrated Falsification Claim
> **Calibrated Rule:**  
> *"Failure under 4× sample multiplicity and 4× optimization exposure would provide evidence against insufficient training exposure or stochastic transition omission as explanations for the E3 deficit under the tested architecture, representation, and hyperparameters. It would not establish that all forms of data limitation, optimization limitation, or representation limitation are absent."*

---

## 7. Primary Endpoint & Evaluative Benchmark Threshold

### 7.1 Authoritative Endpoint Definition
The **Primary Endpoint** of Experiment E4 is:
$$\mathbf{Y}_{\text{primary}} = \text{Held-out spatial cardinal transfer accuracy on the frozen 20 validation cells } (\mathcal{S}_{\text{val}}).$$

- **Operationalization:** Exactly identical to E3 Stage 1 validation. The model is evaluated on $1,000$ single-step transitions sampled from the $20$ validation cells $\mathcal{S}_{\text{val}} = \{(r, c) \mid (r+c) \equiv 0 \pmod 5\}$ using the frozen validation seed stream (`seed + 1000`).
- **Input:** Visual tensor $x_t$, cardinal action token $z \in \{z_0, z_1, z_2, z_3\}$.
- **Prediction:** Latent prediction $\hat{s}_{t+1} = f_\theta(\text{encode}(x_t), E[z])$, passed through frozen `StateVAE` decoder to produce spatial probability distribution $\hat{y} \in \mathbb{R}^{100}$.
- **Scoring:** Trial is correct if $\arg\max_{i} \hat{y}_i = r_{t+1} \times 10 + c_{t+1}$.
- **Cardinal Accuracy:** Fraction of correct trials across all cardinal evaluations:
  $$\text{Acc}_{\text{cardinal}} = \frac{1}{N_{\text{val}}} \sum_{j=1}^{N_{\text{val}}} \mathbb{I}\left( \arg\max \hat{y}^{(j)} = y_{\text{true}}^{(j)} \right).$$

### 7.2 Grounding Benchmark Threshold
- In E3, $\text{Acc}_{\text{cardinal}} \ge 98.0\%$ was an operational precondition gate that aborted Stage 2.
- In E4, because Stage 2 is not part of the design, all scaling conditions run to completion.
- Therefore, $98.0\%$ is designated as the **Grounding Benchmark Threshold** (the historical standard for spatial grounding). The 98.0% numeric threshold remains strictly unchanged.

---

## 8. Secondary Endpoints & Diagnostic Metrics

```
+=======================================================================================================================+
| PRE-REGISTERED SECONDARY ENDPOINTS                                                                                    |
+=======================================================================================================================+
| Metric Name                       | Mathematical Definition & Formulation                                              |
|:----------------------------------|:-----------------------------------------------------------------------------------|
| 1. Null Transition Stability      | Acc_null = Fraction of trials where f_theta(s_t, E[z_null]) decodes to curr_idx    |
|                                   | for z_null in {z4, z5} (Benchmark Threshold: >= 98.0%).                            |
| 2. Latent Transition MSE          | MSE_latent = (1/N) * sum || f_theta(s_t, E[z_card]) - s_{t+1, GT} ||^2             |
|                                   | Evaluated in R^32 latent space against frozen ground truth.                        |
| 3. Correct vs. Error Latent Gap   | Delta_MSE = MSE_latent(incorrect trials) - MSE_latent(correct trials).            |
|                                   | Tracks whether execution error magnitude correlates with decoding failures.        |
| 4. Decoder Target Margin          | Margin = y_hat[target_idx] - max_{j != target_idx} y_hat[j].                       |
|                                   | Measures decoding confidence and separation from competing grid cells.              |
| 5. Directional Accuracy           | Per-action accuracy for U, D, L, R independently:                                  |
|                                   | Acc_U, Acc_D (Vertical mean), Acc_L, Acc_R (Horizontal mean).                     |
| 6. Per-Cell Spatial Accuracy      | Acc(r, c) evaluated on each of the 20 validation cells independently.              |
| 7. Active Codebook Token Count    | Cardinality of active discrete codebook embeddings:                               |
|                                   | K_active = count(i in {0..5} | sum_{j} ||E[i] - E[j]|| > 1e-4).                    |
| 8. Token Semantic Consistency     | Pairwise cosine similarity and Euclidean separation among the 6 token embeddings:  |
|                                   | D_tokens = [ ||E[i] - E[j]|| ] for i, j in {0..5}.                                |
+=======================================================================================================================+
```

---

## 9. Statistical Design & Paired Seed Estimators

### 9.1 Finite Replication Acknowledgment ($N = 3$)
- The authorized replication sample is strictly $N = 3$ seeds ($i \in \{42, 123, 456\}$), mirroring the frozen historical seeds.
- **Epistemic Constraint:** $N = 3$ does not support asymptotic population-level hypothesis testing or high-powered statistical tests ($t$-tests, Wilcoxon signed-rank tests).
- All statistical effects must be interpreted **descriptively** and through **within-seed paired contrasts**.
- No post-hoc $p$-value hacking, power fabrication, or significance threshold creation is permitted.

### 9.2 Paired Estimator Definition
For each seed $i \in \{42, 123, 456\}$ and for each E4 experimental condition, we define the exact paired difference relative to the frozen E3 baseline:
$$\Delta_i = Y_i(\text{E4 Condition}) - Y_i(\text{E3 Baseline}),$$
where $Y_i(\text{E3 Baseline})$ is frozen at the authoritative historical values:
$$Y_{42}(\text{E3}) = 85.30\%, \quad Y_{123}(\text{E3}) = 70.30\%, \quad Y_{456}(\text{E3}) = 69.50\% \quad (\bar{Y} = 75.03\% \pm 8.90\%).$$

---

## 10. Pre-Registered Counterexample Tracking & Regression-to-Mean Qualification

### 10.1 Regression-to-the-Mean Qualification
> [!CAUTION]
> **Statistical Qualification:** In E3, per-cell accuracy on the 20 validation cells was evaluated on finite samples ($n \approx 50$ trials per cell; binomial standard error $\approx 4.0\%\text{--}7.0\%$). Extreme cell values (e.g., the worst 5 or best 5 cells) are susceptible to **statistical regression toward the mean** upon resampling. Therefore, changes in extreme cell performance must be interpreted cautiously, and the primary spatial diagnostic must rely on the **continuous correlation across all 20 cells** with the 6 frozen latent geometric descriptors, rather than isolated extreme-cell subgroups.

```
+=======================================================================================================================+
| PRE-REGISTERED COUNTEREXAMPLE TRACKING DOCKET                                                                         |
+=======================================================================================================================+
| Analysis Category           | Frozen E3 Baseline Observation            | E4 Tracking Requirement & Objective         |
|:----------------------------|:------------------------------------------|:--------------------------------------------|
| Worst 5 Validation Cells    | 1. (2, 8): 42.65% mean (42: 25.9, 123: 26.1)| Report exact per-cell accuracy across all    |
|                             | 2. (1, 9): 51.50% mean (42: 27.1, 123: 53.2)| conditions. Test whether sample multiplicity |
|                             | 3. (7, 8): 52.41% mean (456: 22.22%)       | cures these regional pockets while accounting|
|                             | 4. (5, 0): 62.94% mean (456: 31.58%)       | for expected regression toward the mean.     |
|                             | 5. (4, 1): 66.00% mean (456: 43.90%)       |                                             |
|-----------------------------+------------------------------------------+---------------------------------------------|
| Best 5 Validation Cells     | 1. (4, 6): 92.12% mean (42: 100, 456: 100)| Verify stability of high-performing cells.  |
|                             | 2. (9, 6): 90.91% mean (42: 100, 123: 100)| Check whether scaling degrades or maintains  |
|                             | 3. (1, 4): 89.54% mean (42: 100, 123: 100)| their performance.                          |
|                             | 4. (6, 9): 87.71% mean (123: 100.0%)      |                                             |
|                             | 5. (7, 3): 85.80% mean (42: 100, 456: 100)|                                             |
|-----------------------------+------------------------------------------+---------------------------------------------|
| Center Interior Anomaly     | Cell (5, 5): 68.37% mean                  | Track whether (5, 5) recovers in Seed 456   |
|                             | (Seed 42: 100.0%, Seed 123: 71.2%,        | or remains structurally degraded despite    |
|                             |  Seed 456: 34.0%)                         | maximum exposure.                           |
|-----------------------------+------------------------------------------+---------------------------------------------|
| East/West Spatial Partition | Right-side (c >= 5, n=10): 73.69% mean    | Test whether the east/west performance gap  |
|                             | Left-side  (c < 5,  n=10): 76.73% mean    | persists or equalizes under data scaling.   |
|-----------------------------+------------------------------------------+---------------------------------------------|
| Directional Asymmetry       | Vertical (U, D):   66.49% mean            | Test whether vertical transitions catch up  |
|                             | Horizontal (L, R): 84.28% mean            | to horizontal transitions or if vertical    |
|                             | Gap: 17.79% horizontal advantage          | deficit is an invariant of StateVAE latents.|
|-----------------------------+------------------------------------------+---------------------------------------------|
| Latent Geometry Descriptors | 1. Displacement norm (||Delta s||)        | Compute continuous correlation across all   |
| (Frozen from Latent Audit)  | 2. Norm CV (sigma / mu)                   | 20 cells. Do NOT introduce post-hoc         |
|                             | 3. Centroid distance (||s - s_bar||)      | geometric descriptors after execution.      |
|                             | 4. Centroid cosine alignment              |                                             |
|                             | 5. Min neighbor separation                |                                             |
|                             | 6. Pairwise displacement cosine sim       |                                             |
+=======================================================================================================================+
```

---

## 11. Redefined Interpretation Matrix

To prevent post-hoc rationalization, the scientific interpretation of outcomes is pre-registered strictly:

```
+=================================================================================================================================+
| AUTHORITATIVE FACTORIAL INTERPRETATION MATRIX                                                                                   |
+=================================================================================================================================+
| Observed Factorial Outcome Pattern          | What Becomes More Consistent with Evidence  | What Remains Unresolved                     |
|:--------------------------------------------|:--------------------------------------------|:--------------------------------------------|
| **Pattern A: Improvement Primarily Driven** | Evidence becomes more consistent with       | Whether StateVAE representation is optimal  |
| **by Higher Sample Multiplicity**           | stochastic transition omission and finite   | or whether downstream program induction     |
| ($C_3, C_4 \gg C_1, C_2$)                   | sampling variance contributing materially.  | would succeed on grounded executors.        |
|---------------------------------------------+---------------------------------------------+---------------------------------------------|
| **Pattern B: Improvement Primarily Driven** | Evidence becomes more consistent with       | Whether an alternative optimizer schedule   |
| **by Higher Optimizer Exposure**            | baseline optimization under-convergence at  | or learning rate would yield similar        |
| ($C_2, C_4 \gg C_1, C_3$)                   | 25 epochs contributing materially.          | results with fewer steps.                   |
|---------------------------------------------+---------------------------------------------+---------------------------------------------|
| **Pattern C: Non-Linear Synergy**           | Evidence indicates both dense sampling and  | Exact quantitative partitioning between     |
| **(Interaction Effect)**                    | extended optimization are required together | data density vs. optimization dynamics.     |
| ($C_4 \gg C_1, C_2, C_3$)                   | to navigate the tortuous latent manifold.   |                                             |
|---------------------------------------------+---------------------------------------------+---------------------------------------------|
| **Pattern D: Little or No Improvement**     | Evidence becomes more consistent with       | Whether an alternative executor architecture|
| (Acc <= 80.0% across all conditions;        | structural representation non-equivariance  | could succeed on the exact same StateVAE    |
|  Delta_bar < 3.0%)                          | imposing an asymptotic generalization roof. | latents.                                    |
+=================================================================================================================================+
```

---

## 12. Comparison with Alternative Interventions

```
+=================================================================================================================================+
| COMPARISON OF E4 AGAINST ALTERNATIVE INTERVENTIONAL DESIGNS                                                                     |
+=================================================================================================================================+
| Candidate Intervention      | Causal Classification to Current Question | Confound & Scope Analysis                   |
|:----------------------------|:------------------------------------------|:--------------------------------------------|
| 1. E4: Multiplicity &       | DIRECTLY CAUSAL for sample multiplicity   | Minimal perturbation. Single factor varied. |
|    Exposure Control         | vs. structural limitation question.       | Zero architectural or representation leaks. |
|-----------------------------+------------------------------------------+---------------------------------------------|
| 2. Relative-Coordinate      | ORTHOGONAL / HIGHLY CONFOUNDED            | Replaces StateVAE with (x, y) coordinates.  |
|    Representation           | for the current data-exposure question.   | Collapses d=32 -> d=2; changes loss,        |
|                             |                                           | eliminates manifold; alters 5 factors.      |
|-----------------------------+------------------------------------------+---------------------------------------------|
| 3. Coordinate-Conditioned   | PARTIALLY CAUSAL for executor capacity;  | Retains StateVAE but injects ground-truth   |
|    Executor                 | ORTHOGONAL to data-exposure question.     | (x, y) into executor. Confounds latent      |
|                             |                                           | dynamics with external spatial signals.     |
|-----------------------------+------------------------------------------+---------------------------------------------|
| 4. Alternative Executor     | ORTHOGONAL to data-exposure question;    | Changes network family (e.g. Transformer,   |
|    Architecture             | CAUSAL for architectural capacity.        | GNN). Introduces architectural confounds.   |
|-----------------------------+------------------------------------------+---------------------------------------------|
| 5. Equivariant StateVAE     | ORTHOGONAL to data-exposure question;    | Retrains representation with Lie-group /    |
|    (Lie-algebra / G-equiv)  | DIRECTLY CAUSAL for equivariance.         | contrastive loss. Changes representation.   |
|-----------------------------+------------------------------------------+---------------------------------------------|
| 6. Discrete Symbolic        | ORTHOGONAL to neural grounding;          | Bypasses neural latents entirely with       |
|    Control (Ground Truth)   | CEILING BENCHMARK ONLY.                   | discrete grid simulator.                    |
|-----------------------------+------------------------------------------+---------------------------------------------|
| 7. Full Sequential Repair   | COMPOUND INTERVENTION / TOO CONFOUNDED    | Simultaneously repairs StateVAE, executor,  |
|    (Full Package)           | for single-factor attribution.            | softmax, and codebook. Engineering only.    |
+=================================================================================================================================+
```

---

## 13. Reproducibility & Cryptographic Invariants

If authorized for execution, Experiment E4 must adhere to the following strict reproducibility invariants:

1. **Deterministic StateVAE Binding (INV-E4-01):**
   - Seed 42: `reproduction/checkpoints/state_vae_alpha033_seed42.pt`  
     (`66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14`)
   - Seed 123: `reproduction/checkpoints/state_vae_alpha033_seed123.pt`  
     (`10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf`)
   - Seed 456: `reproduction/checkpoints/state_vae_alpha033_seed456.pt`  
     (`dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4`)
2. **Model Weight Initialization Invariance (INV-E4-02):**
   - Executor ($56,736$ params) and Codebook ($96$ params) initialized via isolated `torch.manual_seed(seed)`.
   - Initial parameter hashes must be computed, verified, and logged prior to epoch 1.
3. **Data Generation Determinism (INV-E4-03):**
   - Training dataset sampled using `np.random.RandomState(seed)`.
   - Validation dataset sampled using `np.random.RandomState(seed + 1000)`.
   - DataLoader shuffled with explicit `torch.Generator().manual_seed(seed)`.
4. **Execution Namespace Separation (INV-E4-04):**
   - All E4 checkpoints and evaluation logs must be stored in a dedicated, isolated namespace:  
     `reproduction/neo_causal_isolation_v2_1/execution/E4_results/`.
   - Historical E3 checkpoints (`E3_v3_1_stage1_seed*.pt`) and logs must remain strictly untouched.

---

## 14. Final Parameter Authorization Docket

The following consequential parameters cannot be deduced from frozen evidence and remain strictly subject to explicit human scientific authorization:

```
+=======================================================================================================================+
| E4 CONSEQUENTIAL PARAMETER AUTHORIZATION DOCKET (5 UNRESOLVED DECISIONS)                                              |
+=======================================================================================================================+
| Parameter Description           | Proposed Alternatives                    | Authorization Status                     |
|:--------------------------------|:-----------------------------------------|:-----------------------------------------|
| 1. Factorial Structure          | Option C (2x2 Factorial Design) vs.      | UNRESOLVED —                             |
|                                 | Option B (1D Ladder with Fixed Epochs)   | HUMAN SCIENTIFIC AUTHORIZATION REQUIRED  |
| 2. Empirical Pool (N) Levels    | {2,500, 10,000} (2-level endpoint) vs.   | UNRESOLVED —                             |
|                                 | {2,500, 5,000, 10,000} (3-level curvature| HUMAN SCIENTIFIC AUTHORIZATION REQUIRED  |
| 3. Dataset Relationship         | Independently drawn datasets vs.         | UNRESOLVED —                             |
|                                 | Nested dataset (prefix preservation)     | HUMAN SCIENTIFIC AUTHORIZATION REQUIRED  |
| 4. Sampling Distribution Mode   | Uniform Random Sampling with replacement | UNRESOLVED —                             |
|                                 | vs. Exact Balanced 320 multiple          | HUMAN SCIENTIFIC AUTHORIZATION REQUIRED  |
| 5. Optimizer Step Budget        | {1,000, 4,000} steps (S_max = 4,000) vs. | UNRESOLVED —                             |
|                                 | Alternative step allocation              | HUMAN SCIENTIFIC AUTHORIZATION REQUIRED  |
+=======================================================================================================================+
```

---

## 15. Execution Authorization Boundary

```
================================================================================
E4 STATUS:
PROSPECTIVE DESIGN ONLY (v1.2 FROZEN)

TRAINING:
NOT AUTHORIZED

EVALUATION:
NOT AUTHORIZED

CODE MODIFICATION:
NOT AUTHORIZED

CHECKPOINT CREATION:
NOT AUTHORIZED

HISTORICAL ARTIFACTS:
FROZEN

INTERACT:
STRICTLY HALTED

NEXT GOVERNANCE REQUIREMENT:
SEPARATE HUMAN SCIENTIFIC REVIEW AND EXECUTION AUTHORIZATION
================================================================================
```
