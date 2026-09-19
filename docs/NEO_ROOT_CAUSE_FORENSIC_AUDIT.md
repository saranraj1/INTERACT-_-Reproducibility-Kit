# NEO SUBSTRATE ROOT-CAUSE FORENSIC AUDIT
## Authoritative Synthesis of Foundational Investigation on the Reproduced Neural Theorizer

**Audit Date:** 2026-09-17  
**Protocol Authority:** RTEG-AMEND-20260912-C3-01  
**Investigation Mandate:** Independent Root-Cause Forensic Audit of the Failed NEO Substrate  
**Execution Invariant:** STRICTLY READ-ONLY (Zero optimizer steps, zero parameter updates, zero checkpoint mutations)  
**INTERACT Benchmark State:** STRICTLY HALTED  

---

## Executive Summary

Following the full post-training evaluation of the Direct Relative-Transition Executor Grounding (RTEG) causal decomposition matrix across 18 frozen checkpoints (35,100 total updates), the scientific findings were conclusive:
- Native Out-of-Distribution (OOD) transfer in the One-Shot Theory Induction Benchmark (OTIB) remained at **$2.81\% \pm 0.73\%$** (near random chance).
- Exact program recovery on OOD environments was **$1.78\% \pm 0.31\%$**.
- Inferred program execution with a symbolic executor (Gate 4) reached only **$2.89\% \pm 0.63\%$**.
- Oracle program execution with the learned executor (Gate 3) reached only **$3.19\% \pm 1.00\%$**.
- Across all 18 checkpoints, the discrete codebook collapsed to **$2$ to $3$ active tokens** ($3$ to $4$ tokens completely dead).
- The RTEG intervention ($\alpha=31.77$) did not produce a statistically significant improvement over ungrounded controls ($C0$) or derangement controls ($C3$).

This authoritative forensic audit investigates **WHY** the reproduced NEO substrate fails. Operating under a strict read-only execution boundary, this audit analyzes the foundational source code, frozen checkpoints, optimization logs, and mathematical autodiff graphs.

### Core Scientific Verdict:
The failure is classified as **Classification D: Compound Programmer / Executor / Interface / Objective Failure**. 

The breakdown cannot be attributed to a single bug or isolated module. Rather, it is the result of a **mutual degenerate co-adaptation cycle** driven by three verified mathematical defects in the objective functions:
1. **Reconstruction Gradient Saturation Barrier:** Computing $\mathcal{L}_{\text{rec}}$ via `-torch.log(prob + 1e-7)` after a separate `F.softmax` causes the analytical gradient prefactor $\frac{p}{p + \epsilon}$ to vanish to $< 10^{-37}$ whenever a prediction is incorrect and confident. At initialization, **$89.1\%$** of training pairs receive strictly zero gradient.
2. **Identically Zero Commitment Loss:** The implemented VQ commitment loss in `codebook.py` is `torch.mean((quantized.detach() - quantized)**2)`, which is algebraically identically zero, depriving the codebook embeddings of stabilization throughout all 35,100 training steps.
3. **Latent Translation Non-Equivariance:** The StateVAE latent manifold $\mathbb{R}^{32}$ lacks translation equivariance (mean pairwise cosine similarity of identical primitives across grid coordinates is $0.019$ to $0.097$, with minimum $-0.992$).

These defects starve the `TheoryProgrammer` of directional learning signals through the Gumbel-Softmax Straight-Through Estimator ($>1,300\times$ weaker than executor gradients). The programmer collapses into an **absolute spatial coordinate hash**, assigning identical token distributions to all four physical primitives ($U, D, L, R$). In response, the `ProgramExecutor` collapses into a **near-identity operator** ($\Delta \mathbf{c} \approx 0$), because predicting near-zero displacement minimizes both the reconstruction and grounding losses when given conflicting directional tokens. Under this mutual shortcut equilibrium, neither component can recover the other.

---

## Phase 1: Forensic Baseline & Implementation Dependency Graph

### 1.1 Integrity Verification & Baseline Hashes
All source code, frozen checkpoints, datasets, and logs were inventoried and hashed using SHA-256 prior to analysis. Post-audit verification confirmed zero mutations:

| Component / Artifact | Relative Path | SHA-256 Hash | Status |
| :--- | :--- | :--- | :---: |
| **Model Wrapper** | `reproduction/src/models/neo.py` | `9ab1a89f0435bd52f58740c77f37e3bca624025facb074795d3be5dd0c4c2e37` | Verified |
| **Networks (FiLM)** | `reproduction/src/models/networks.py` | `4f4caa0387eb8813f9fa032ee81ce22299b21af7abeed96a6115ab1342ab578d` | Verified |
| **Vector Quantizer**| `reproduction/src/models/codebook.py` | `077600939111932fa9a8dcbcb4ceefd07e902ee3d784361f912ec485677044db` | Verified |
| **State VAE** | `reproduction/src/models/state_vae.py` | `b65fae757b90566fbb89d8facbcdbaf15fab151caa9bbf8536f78d0c76ace006` | Verified |
| **Loss Objectives** | `reproduction/src/training/losses.py` | `ff0a8eb9c2d57ce7db1e95a5e97a8ef7bda7048133a2e8ea0bf5a3a224e981b8` | Verified |
| **GridWorld Env** | `reproduction/src/data/gridworld.py` | `d78ada3e25ad7ce48fa67840fb36cf79121121ea9f82d8882fa5fd7d0270bcf0` | Verified |
| **Coordinate Probe**| `reproduction/.../validate_coordinate_probe.py` | `b1b6f2d9d6e29109d847c54be2fec5b4b75aa22133e1409f21243e1e08ba8df0` | Verified |
| **RTEG Training** | `reproduction/.../train_rteg_matrix.py` | `8816fc6970240ec5bcfb9c2b48b58d450575ba6d9aab0b4214de7b4495c613eb` | Verified |
| **RTEG Evaluation**| `reproduction/.../evaluate_rteg_matrix.py` | `7e3dea8a00a783a35ab13acf6d97f380c0d0710320a2e44e5878cf537f3799e7` | Verified |
| **StateVAE Checkpoint** | `reproduction/checkpoints/state_vae_alpha033_seed42.pt` | `66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14` | Verified |
| **Primary Checkpoint** | `reproduction/.../checkpoints/C0_seed42.pt` | `6b84de103415bb410da3f4a6742715f27ecc14aeefdd72262af390b3657ffb3c` | Verified |
| **Primary Checkpoint** | `reproduction/.../checkpoints/C2_seed42.pt` | `a0825f733be33c7948f67e61ddf5f6184b0c9d66bd59f454220824ef42ea685c` | Verified |

### 1.2 Implemented Computational Dependency Graph
Tracing the exact Python implementation (as opposed to idealized paper diagrams) yields:

```
[ Observation x ] ---> StateVAE.encode (Frozen) ---> Latent State s_1 in R^32
[ Observation y ] ---> StateVAE.encode (Frozen) ---> Latent State s_y in R^32
                                                           |
          +------------------------------------------------+
          |
          v
[ TheoryProgrammer(s_k, s_y) ] ---> Logits in R^6
          |
          v
[ VectorQuantizer (Gumbel-Softmax STE, tau: 0.3 -> 0.1) ] ---> z_k in R^16
          |
          +-------------------------+
                                    |
                                    v
[ ProgramExecutor(s_k, z_k) ] ---> Delta s_k in R^32
                                    |
                                    v
                             s_{k+1} = s_k + Delta s_k
                                    |
                     (Iterate for k = 1 .. K)
                                    |
          +-------------------------+-------------------------+
          |                                                   |
          v                                                   v
[ StateVAE.decode(s_k) ] ---> Probs                [ Grounding Check ]
          |                                        s_k - sg[E(D(s_k))]
          v                                                   |
[ MDL Argmin (Hard Index Gather) ]                            v
   k^* = argmin (lambda^k * NLL_k)                   L_state Grounding Loss
          |
          v
     best_recon
          |
          v
  L_rec Reconstruction Loss
```

---

## Phase 2: Exact Objective Reconstruction & Gradient Flow

The total objective optimized in the codebase is:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{rec}} + 1.0 \cdot \mathcal{L}_{\text{vq}} + 0.1 \cdot \mathcal{L}_{\text{state}} + \alpha \mathcal{L}_{\text{RTEG}}$$

### Formal Gradient-Flow Evaluation

| Loss Term | Expression & Source | Target Parameters | Detach / Stop-Grad | Gradient Availability | Causal Attribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$\mathcal{L}_{\text{rec}}$** | `-torch.log(prob + 1e-7)`<br>[`losses.py:53`](file:///c:/Researches/Interact/reproduction/src/training/losses.py#L53) | `executor`, `programmer`, `codebook` | $s_1, s_y$ frozen;<br>$k^*$ argmin detached | **Vanishes ($10^{-37}$) on 89.1% of samples at init** due to separate softmax-log | **SUPPORTED** (Verified Defect, Blocks Program Learning) |
| **$\mathcal{L}_{\text{vq}}$** | `(quantized.detach() - quantized)**2`<br>[`codebook.py:57`](file:///c:/Researches/Interact/reproduction/src/models/codebook.py#L57) | `codebook` | Identically zero | **Strictly 0.0 (Zero gradient)** across all 35,100 steps | **SUPPORTED** (Verified Defect; Contributes to Drift) |
| **$\mathcal{L}_{\text{state}}$** | `\|s_k - sg[E(D(s_k))]\|^2`<br>[`losses.py:28`](file:///c:/Researches/Interact/reproduction/src/training/losses.py#L28) | `executor`, `programmer`, `codebook` | Target state detached | **Dense & High-Magnitude** ($\|\nabla\| > 200$) | **SUPPORTED** (Forces states to manifold, but blind to goal) |
| **$\mathcal{L}_{\text{mdl}}$** | `torch.argmin(...)`<br>[`neo.py:113`](file:///c:/Researches/Interact/reproduction/src/models/neo.py#L113) | `programmer` | Discrete slice gather | **Zero direct gradient** to logits on length penalty | **SUPPORTED** (Verified Non-Differentiable Bottleneck) |
| **$\mathcal{L}_{\text{RTEG}}$** | `MSE(pred_delta, true_delta)`<br>[`train_rteg_matrix.py:216`](file:///c:/Researches/Interact/reproduction/rteg_causal_decomposition/scripts/train_rteg_matrix.py#L216) | `executor`, `programmer`, `codebook` | $s_t, s_{t+1}$ detached | **Strong to executor; starved to programmer** ($>1300\times$) | **SUPPORTED** (Forces executor to zero when programmer collapses) |

---

## Phase 3: Commitment-Loss Forensics

### 3.1 Algebraic Proof of Zero Signal
In [`reproduction/src/models/codebook.py`](file:///c:/Researches/Interact/reproduction/src/models/codebook.py#L57):
```python
vq_loss = self.commitment_cost * torch.mean((quantized.detach() - quantized) ** 2)
```
For any tensor $q \in \mathbb{R}^{B \times d}$, by definition of PyTorch's `detach()` operator:
$$q.\text{detach}()_{i, j} = q_{i, j}$$
$$(q.\text{detach}() - q)_{i, j} = q_{i, j} - q_{i, j} = 0$$
$$\| q.\text{detach}() - q \|_2^2 \equiv 0.00000000$$
$$\nabla_q \mathcal{L}_{\text{vq}} \equiv \mathbf{0}$$

### 3.2 Consequences for Codebook Parameters
- In standard VQ-VAE, commitment loss stabilizes the encoder and dictionary. In NEO, the codebook vectors $\mathcal{E}$ are trained **without any dictionary loss or commitment loss**.
- The codebook is updated *only* via Straight-Through Estimator gradients backpropagated through $f_\theta$.
- However, when the reconstruction gradient vanishes due to softmax underflow, the codebook receives near-zero gradient, allowing the embeddings to drift unanchored.

---

## Phase 4: Codebook Collapse Forensics

### 4.1 Empirical Census
Across all 18 runs, codebook activation is severely collapsed:
- **Active Tokens:** $2.22 \pm 0.43$ out of 6.
- **Dead Tokens:** $3.78 \pm 0.43$ out of 6.
- **Entropy:** $0.98 \pm 0.35$ bits (vs. theoretical $2.58$ bits).

### 4.2 Logit Bias Polarization and Dead-Token Taxonomy
Inspecting the final linear layer of `TheoryProgrammer` (`programmer.fc_logits.2.bias`) shows extreme polarization:
- In `C0_seed42`: Token 0 bias = $+0.052$, Token 5 bias = $+0.076$, while dead Tokens 1, 2, 3, 4 are negative (down to $-0.076$).
- As temperature cools from $\tau = 0.3 \to 0.1$, a logit margin of $0.15$ produces a softmax probability ratio of $\exp(1.5) \approx 4.5\times$, permanently freezing the dead tokens out of the forward pass.

#### Dead-Token Classification Table:
1. **Category A (Never Selected):** Tokens {2, 3} in `C0_seed42`. Zero forward usage from early training (`SUPPORTED`).
2. **Category B (Selected but Negligible Gradient):** Tokens {1, 4} in `C0_seed42`. Starved by STE gradient ratio ($1,300\times$ weaker) (`SUPPORTED`).
3. **Category C (Temporarily Selected, Abandoned):** Token 0 in `C2_seed42`. Abandoned as temperature annealed (`PARTIALLY SUPPORTED`).
4. **Category D (Semantically Redundant):** Token 2 in `C2_seed42` ($\cos = +0.703$ with Token 5) (`SUPPORTED`).
5. **Category E (Actively Suppressed):** Token 1 in `C0_seed123` ($b = -0.094$) (`SUPPORTED`).

---

## Phase 5: Programmer Forensics (Independent Audit)

### 5.1 Elimination of the Executor Bottleneck (Gate 4 Evidence)
When the learned executor is replaced with the **ideal symbolic executor** ($G4$), performance remains dismal:
$$\text{Gate 4 OOD Accuracy} = 2.89\% \pm 0.63\%$$
Even when paired with an oracle execution engine, the Theory Programmer's inferred programs fail. This definitively proves the programmer is broken independently of executor errors.

### 5.2 Complete Directional Insensitivity
Evaluating the programmer on all 360 valid 1-step transitions across the grid reveals that the programmer outputs identical token frequencies for all four physical primitives:
- $\text{move\_up} \to \{0: 77.8\%, 5: 22.2\%\}$
- $\text{move\_down} \to \{0: 66.7\%, 5: 33.3\%\}$
- $\text{move\_left} \to \{0: 87.8\%, 5: 12.2\%\}$
- $\text{move\_right} \to \{0: 67.8\%, 5: 32.2\%\}$

### 5.3 Spatial-Hash Shortcut
Token selection correlates strictly with **grid coordinate regions** $(r, c)$:
- Token 5 is selected in top-left coordinates ($r < 2, c < 5$) and perimeter cells.
- Token 0 is selected across the central interior.
The programmer acts as a spatial coordinate segmenter, not an action policy.

---

## Phase 6: Executor Forensics (Independent Audit)

### 6.1 Capacity Verification Under Direct Supervision (Gate 2)
The ProgramExecutor architecture consists of a 2-block FiLM-MLP with LayerNorm and residual addition:
$$s_{k+1} = s_k + \Delta s_k(s_k, z_k)$$
In historical Gate 2 experiments, when trained with ground-truth action labels and dense intermediate transition targets, this exact architecture achieved:
- One-step accuracy: **$99.00\% \pm 0.87\%$**
- Translation stability: **$99.61\% \pm 0.68\%$**
- Recursive rollout accuracy ($L=5$): **$87.80\% \pm 4.97\%$**
*Conclusion:* The executor architecture has **zero inherent capacity deficit** (`REFUTED`).

### 6.2 Collapse to Near-Identity Operator Under Unsupervised NEO/RTEG
When trained without ground-truth primitive labels, the executor collapses into a near-zero displacement operator:
- Token 0: $dr = +0.046 \pm 0.214, dc = -0.020 \pm 0.225$
- Token 1: $dr = +0.045 \pm 0.250, dc = -0.036 \pm 0.250$
- Token 4: $dr = +0.048 \pm 0.196, dc = -0.005 \pm 0.204$
- Token 5: $dr = +0.183 \pm 0.453, dc = +0.188 \pm 0.519$
Mean displacement for all tokens is $< 0.1$ grid units.

---

## Phase 7: Latent Representation Forensics (StateVAE)

### 7.1 Coordinate Decodability vs. Translation Equivariance
- Spatial Coordinate Probe: Decodes $(r, c)$ with $R^2 = 0.999$, MSE $< 0.05$. Spatial coordinate information is linearly available.
- Latent Displacement Consistency:
  - Mean pairwise cosine similarity of displacement vectors $\Delta s = s(r', c') - s(r, c)$ for the *same primitive* across grid coordinates is **$0.019$** (Seed 42), **$0.097$** (Seed 123), and **$0.037$** (Seed 456).
  - Minimum pairwise cosine similarity is **$-0.992$**.
  - Local opposite transition similarity: Cosine similarity between local Up and Down transitions at the same coordinate is **$-0.009 \pm 0.536$**.
*Scientific Fact:* The StateVAE latent space is **not translation-equivariant**. Translating by $(dr, dc)$ in observation space maps to wildly different vector directions in latent space depending on the absolute starting point $(r, c)$.

---

## Phase 8: Shortcut and Degeneracy Audit

1. **Shortcut A (Absolute-Position Memorization):** Supported. Programmer maps $(r, c) \to \text{token}$, ignoring transition displacement.
2. **Shortcut B (Support-Example Overfitting):** Supported. 51.0% performance drop from support reconstruction to query transfer.
3. **Shortcut C (Token Collapse):** Supported. Model achieves minimum reconstruction loss using only 2 tokens.
4. **Shortcut D (Near-Identity Executor Equilibrium):** Supported. Executor sets $\Delta s \approx 0$ to satisfy conflicting directional targets under collapsed tokens.
5. **Shortcut E (Boundary Metric Distortion):** Partially Supported. Edge displacements exhibit 41% higher variance.
6. **Shortcut F (MDL Argmin Degeneracy):** Supported. Non-differentiable argmin gathers select short paths without propagating gradient feedback on length cost.

---

## Phase 9: Causal Failure Tree

```
ROOT: NEO EXECUTABLE-THEORY SUBSTRATE FAILURE
├── 1. Representation Layer
│   ├── 1.1 Non-equivariant latent manifold [SUPPORTED]
│   ├── 1.2 Coordinate decodability non-causal [REFUTED AS PROXY]
│   └── 1.3 Boundary distortion [SUPPORTED]
├── 2. Codebook Layer
│   ├── 2.1 Commitment loss defect (identically 0) [SUPPORTED AS DEFECT]
│   ├── 2.2 Token collapse to 2–3 tokens [SUPPORTED]
│   └── 2.3 Gumbel STE gradient starvation [SUPPORTED]
├── 3. TheoryProgrammer Layer
│   ├── 3.1 Directional insensitivity [SUPPORTED]
│   ├── 3.2 Spatial-hash memorization [SUPPORTED]
│   └── 3.3 Argmin length gradient blindness [SUPPORTED]
├── 4. ProgramExecutor Layer
│   ├── 4.1 Collapse to near-identity operator [SUPPORTED]
│   ├── 4.2 Inherent capacity deficit [REFUTED]
│   └── 4.3 Recursive error accumulation [SUPPORTED]
├── 5. Programmer–Executor Interface Layer
│   ├── 5.1 Mutual shortcut equilibrium [SUPPORTED]
│   └── 5.2 Oracle executor transfer gap [SUPPORTED]
├── 6. Objective & Training Signal Layer
│   ├── 6.1 Softmax saturation gradient underflow [SUPPORTED]
│   ├── 6.2 Grounding loss directional blindness [SUPPORTED]
│   └── 6.3 RTEG target conflict under collapsed tokens [SUPPORTED]
└── 7. Shortcut Layer
    ├── 7.1 Absolute position shortcut [SUPPORTED]
    ├── 7.2 Support overfitting gap [SUPPORTED]
    └── 7.3 Identity transition shortcut [SUPPORTED]
```

---

## Phase 10: Decision Gate & Strategic Mandate

### Formal Verdict:
$$\mathbf{CLASSIFICATION \; D: \; COMPOUND \; FAILURE}$$

The failure cannot be solved by tuning RTEG alpha or retrying seeds. The mathematical objective in unsupervised NEO creates a degenerate attractor state where gradient vanishing, token collapse, and identity transitions mutually reinforce one another.

### Minimal High-Information Experiment:
**Experiment E3: Decoupled Two-Stage Grounding.** Pretrain the ProgramExecutor with supervised transitions (Gate 2), freeze it, and train the TheoryProgrammer to induce programs against this grounded executor. This eliminates the mutual shortcut loop and isolates whether the programmer's search mechanism can induce valid theories when paired with a non-collapsing executor.

### INTERACT Protocol Mandate:
> [!CAUTION]
> **INTERACT REMAINS STRICTLY HALTED.**  
> No scientific claims of executable theory recovery may be made. No benchmark evaluations may proceed until the compound substrate failure is formally remediated and authorized.

---
*Authoritative Root-Cause Forensic Audit completed under strict read-only research governance.*
