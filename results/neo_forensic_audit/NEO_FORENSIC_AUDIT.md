# FORENSIC REPRODUCTION AUDIT OF L2T / NEO

> **Post-Audit Errata (`F-01`, `F-07`, `F-08`):** While `codebook.py` indeed had a zero-gradient VQ bug (`F-02`), two claims in the historical table below were later revised: (1) legacy `neo.py` MDL scoring used `lambda_mdl**k * nll` (which *decreases* length penalty as `k` grows for `lambda_mdl < 1` rather than additive `-log(lambda_mdl) * k`, `F-01`), and (2) `losses.py` used `softmax + 1e-7 + log` (`F-07`, later shown by the Confirmation Suite not to alter Stage-1 saturation). Active source modules in `reproduction/src/` and `reproduction/recovery/` have been patched (`fix/publication-readiness`).

**Document Version:** 1.0  
**Date:** September 2026  
**Status:** COMPLETE / FROZEN  
**Target Architecture:** Neural Theorizer (NEO) & State-VAE on OTIB-GridWorld  
**Primary Reference:** *Learning to Theorize the World from Observation* (Baek et al., ICML 2026)  
**Artifacts Generated:** `reproduction/results/neo_forensic_audit/neo_forensic_manifest.json`  

---

## 1. EXECUTIVE VERDICT

### Central Question
> **Is the observed 9.75–14.75% NEO spatial accuracy an expected consequence of our intentionally reduced-compute reproduction, or does it indicate a reproduction/implementation/protocol mismatch relative to the original L2T/NEO work?**

### Audit Verdict: DUAL-FACTOR FAILURE (R1: Implementation Bug + R4: Compute Deficit + R2: Protocol Mismatch)

The forensic audit conclusively determines that the ~10–15% spatial accuracy and 85–90% coordinate error observed in the frozen NEO checkpoints stems from **three compounding factors**, rather than a single benign compute scaling curve:

1. **Fatal Implementation Defect (R1): Dead Commitment Loss in Codebook**  
   In `reproduction/src/models/codebook.py:57`, the VQ commitment loss was implemented as:
   $$\mathcal{L}_{\text{vq}} = \beta \cdot \text{mean}\left( (\text{sg}[\mathbf{z}] - \mathbf{z})^2 \right)$$
   Because `quantized.detach() - quantized` evaluates to numerical zero everywhere, its gradient is identically zero. The discrete commitment loss was **mathematically dead ($\mathcal{L}_{\text{vq}} \equiv 0.0000$) throughout the entire training process across all seeds**. Codebook vectors received no stability/commitment pull, preventing clean discrete code separation.

2. **Severe Computational Deficit (R4): 95.2× Reduction in Gradient Iterations**  
   The authoritative ICML 2026 specification (`gridworld_hyperparameters.txt`, Appendix C) trains on **100,000 support-query pairs for 100 epochs** (batch size 128 $\approx 78,125$ gradient iterations). Our reproduction trained on **3,000 pairs for 35 epochs** (batch size 128 $\approx 820$ gradient iterations). The reproduction executed **less than 1.05% of the original training iterations** (108 seconds on CPU/single-GPU), leaving the joint induction of discrete latent program semantics radically undertrained.

3. **Evaluation Protocol Mismatch (R2): OTIB Transferability vs. Static Open-Loop Rollouts**  
   The original paper evaluates **OTIB Transferability**: given a support demonstration $(x_s, y_s)$ at test time, the Theory Programmer dynamically infers a latent program $\tau^* = (z_1, \dots, z_{k^*})$ which is then executed on query $x_q$. The paper never evaluates static single-step physical navigation using a pre-assigned mapping $M(a) = \arg\max_c C[c, a]$. In our reproduction, because the codebook never separated into the four cardinal directions (Action Primitiveness reached only 0.08–0.19 due to the dead VQ loss and 95× compute deficit), the static mapping $M(a)$ collapsed, producing ~10–15% single-step accuracy.

4. **The State-VAE is NOT the Bottleneck**  
   Independent evaluation of the frozen State-VAE checkpoints across all 100 canonical grid states yielded **100.0% reconstruction accuracy (Seed 42), 99.0% (Seed 123), and 100.0% (Seed 456)**, with mean categorical NLL $\le 0.033$ nats. The observation encoder and decoder operate with near-perfect spatial precision.

5. **Transition Models Collapsed to Identity / Directional Dominance**  
   Hand-tracing 10 individual transitions revealed that Seed 42 collapsed to an **identity/stationary operator** (all 6 codebook entries predict staying in place with probability $>0.989$), Seed 123 collapsed to an **identity or single-direction operator** (predicting Up or staying in place with probability 1.0), and Seed 456 collapsed into entangled diagonal jumps.

---

## 2. ORIGINAL L2T/NEO SPECIFICATION

Authoritative specification recovered directly from the ICML 2026 LaTeX sources (`main_arxiv.tex`, `gridworld_hyperparameters.txt`, Appendix C):

| Component | Original Specification (Baek et al., ICML 2026) | Our Implementation (`reproduction/src`) | Match? | Evidence Provenance |
| :--- | :--- | :--- | :---: | :--- |
| **Domain** | GridWorld $10 \times 10$ single object | GridWorld $10 \times 10$ single object | **MATCH** | Paper Sec 5.1; `gridworld.py:12` |
| **Observation Space** | $1 \times 10 \times 10$ one-hot binary occupancy | $1 \times 10 \times 10$ float32 tensor | **MATCH** | Paper App C.1; `gridworld.py:57` |
| **Action Primitives** | 4 ground truth: $\{U, R, D, L\}$ | 4 ground truth: $\{U, R, D, L\}$ | **MATCH** | Paper Table 6; `gridworld.py:15` |
| **Boundary Dynamics** | Boundary clamping / valid start sampling | Clamping with `is_valid_trajectory` | **MATCH** | Paper App C.3; `gridworld.py:75` |
| **State VAE Architecture** | CNN Encoder (Conv-ReLU-Conv) + CNN Decoder | CNN Encoder + CNN Decoder ($d_{\text{latent}}=32$) | **MATCH** | Paper Table 1; `state_vae.py:17` |
| **State Dimension** | $d_{\text{state}} = 32$ | $d_{\text{state}} = 32$ | **MATCH** | `gridworld_hyperparameters.txt:33` |
| **Theory Programmer** | FiLM-MLP ($d_{\text{model}}=32, d_{\text{ff}}=128$), outputs categorical | FiLM-MLP ($d_{\text{model}}=32, d_{\text{ff}}=128$) | **MATCH** | `gridworld_hyperparameters.txt:70` |
| **Program Executor** | FiLM-MLP ($d_{\text{model}}=32, d_{\text{ff}}=128$), Markov transition | FiLM-MLP ($d_{\text{model}}=32, d_{\text{ff}}=128$) | **MATCH** | `gridworld_hyperparameters.txt:71` |
| **Codebook Size** | $|\mathcal{E}| = 6$ discrete tokens | $|\mathcal{E}| = 6$ discrete tokens | **MATCH** | `gridworld_hyperparameters.txt:81` |
| **Action Dimension** | $d_{\text{action}} = 16$ | $d_{\text{action}} = 16$ | **MATCH** | `gridworld_hyperparameters.txt:75` |
| **Quantization Method** | Gumbel-Softmax straight-through ($\tau: 0.3 \to 0.1$) | Gumbel-Softmax straight-through ($\tau: 0.3 \to 0.1$) | **MATCH** | `gridworld_hyperparameters.txt:83` |
| **Commitment Loss** | $\mathcal{L}_{\text{vq}} = \beta \|\mathbf{e} - \text{sg}[\mathbf{z}]\|^2$, $\beta=0.25$ | `commitment_cost * (quant.detach() - quant)**2` | **MISMATCH (BUG)** | `codebook.py:57` (evaluates to 0.0) |
| **State Grounding Loss** | $\mathcal{L}_{\text{state}} = \sum_{k=1}^K \|s_k - \text{sg}[E(D(s_k))]\|^2$, $\lambda=0.1$ | Decode-encode cycle with stop-gradient, $\lambda=0.1$ | **MATCH** | Paper Eq 7; `losses.py:28` |
| **MDL Length Selection** | $k^* = \arg\min_k \lambda_{\text{MDL}}^k \ell(y, \hat{y}_k)$, $\lambda_{\text{MDL}}=0.95$ | $k^* = \arg\min_k \lambda_{\text{MDL}}^k \text{NLL}(y, \hat{y}_k)$, $\lambda=0.95$ | **MATCH** | Paper Eq 5; `neo.py:109` |
| **Two-Timescale LR** | Policy LR scale 0.25, Transition LR scale 1.0 | Policy LR scale 0.25, Transition LR scale 1.0 | **MATCH** | `gridworld_hyperparameters.txt:64` |
| **Optimizer** | AdamW, lr=5e-4, wd=1e-2, Cosine scheduler | AdamW, lr=5e-4, wd=1e-2, Cosine scheduler | **MATCH** | `gridworld_hyperparameters.txt:53` |
| **Unroll Horizon $K$** | $K=4$ (training/ID), $K=10$ (Length OOD) | $K=4$ (training/ID), $K=10$ (Length OOD) | **MATCH** | `gridworld_hyperparameters.txt:77` |
| **Dataset Size** | $N_{\text{train}} = 100{,}000$ pairs | $N_{\text{train}} = 3{,}000$ pairs | **MISMATCH (REDUCTION)** | Paper App C.3; `REPRODUCTION_REPORT.md` |
| **Training Epochs** | 100 epochs (NEO), 500 epochs (State-VAE) | 35 epochs (NEO), 50 epochs (State-VAE) | **MISMATCH (REDUCTION)** | `gridworld_hyperparameters.txt:60` |
| **Test Evaluation Metric**| OTIB Transferability: $\mathbf{1}[\text{Dec}(f_{\tau^*}(E(x_q))) == y_q]$ | INTERACT: Static mapped code $M(a)$ single-step | **MISMATCH (PROTOCOL)** | Paper Eq 10; `run_interact2d_audit.py` |

---

## 3. RECONSTRUCTION OF COMPUTATIONAL REDUCTIONS

| Parameter | Original Specification | Reproduction Setting | Reduction Magnitude | Could Materially Affect Accuracy? |
| :--- | :---: | :---: | :---: | :--- |
| **$N_{\text{train}}$ (Unique Pairs)** | 100,000 | 3,000 | **33.3× reduction** | **YES (Critical)**: Joint induction requires observing diverse compositions. |
| **NEO Epochs** | 100 | 35 | **2.86× reduction** | **YES (Critical)**: Combined with $N_{\text{train}}$, total updates collapsed. |
| **Total Gradient Steps** | ~78,125 steps | ~820 steps | **95.2× reduction** | **YES (Decisive)**: 820 steps is insufficient to train a FiLM-MLP + codebook. |
| **State-VAE Epochs** | 500 | 50 | 10.0× reduction | **NO**: State-VAE converged to 100% accuracy on canonical states. |
| **Batch Size** | 128 | 128 | 1.0× (No reduction) | No. |
| **Base Learning Rate** | $5 \times 10^{-4}$ | $5 \times 10^{-4}$ | 1.0× (Identical) | No. |
| **Codebook Size** | 6 | 6 | 1.0× (Identical) | No. |
| **State Latent Dim** | 32 | 32 | 1.0× (Identical) | No. |
| **Action Latent Dim** | 16 | 16 | 1.0× (Identical) | No. |
| **Hidden / FF Dim** | 32 / 128 | 32 / 128 | 1.0× (Identical) | No. |
| **Precision** | bf16-mixed | fp32 (CPU/PyTorch) | Numerical precision difference | Negligible impact on convergence. |
| **Hardware** | Modern GPU | CPU / Standard Workstation | ~108s wall-clock per run | Training terminated before learning could occur. |

---

## 4. AUDIT OF DATASET FIDELITY & TARGET VALIDATION

### 4.1 Ground-Truth Semantics & Boundary Verification
The dataset implementation in `reproduction/src/data/gridworld.py` was inspected against Paper Appendix C.3:
- **Grid Dimensions:** Exactly $10 \times 10$.
- **Binary Occupancy:** One-hot representation $1 \times 10 \times 10$, where `t[0, r, c] = 1.0`.
- **Direction Vectors:** `DELTAS = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}`.
- **Boundary Handling:** Correctly checks `is_valid_trajectory` to guarantee starting positions allow execution without clipping for ID/OOD training.
- **Anchor Programs:** Anchors `UUU, DDD, LLL, RRR` are present in all training splits.
- **Alpha 0.33 Programs:**
  - Training: Anchors + `['U', 'LU', 'DL', 'DR', 'DD', 'DDL', 'DRR']`.
  - Compositional OOD: `['L', 'R', 'D', 'LL', 'RR', 'UU', 'RU', 'RRL', 'LLU', 'DLL', 'RUU', 'DDR', 'RRU']`.
  - Crucial Property: Primitives `L`, `R`, and `D` **never appear in isolation in training**. They only appear in triple anchors or entangled compositions. This exactly reproduces the paper's specification.

### 4.2 The Most Dangerous Possibility: Coordinate / Target Mismatches
We conducted an adversarial trace to verify whether an off-by-one error, row/column swap, or coordinate convention mismatch was responsible for the low accuracy.

**Ten Hand-Inspectable Examples Traced Through the Full Pipeline:**

| Seed | Input $(r, c)$ | Action | Expected $(r', c')$ | Mapped Code $M(a)$ | Predicted $(\hat{r}, \hat{c})$ | Correct? | Stay-in-Place? | $P(\text{pred})$ | $P(\text{true})$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | (5, 5) | U | (4, 5) | Code 1 | **(5, 5)** | ❌ No | ✅ Yes | 0.99997 | $2.18 \times 10^{-15}$ |
| **42** | (5, 5) | R | (5, 6) | Code 1 | **(5, 5)** | ❌ No | ✅ Yes | 0.99997 | $1.37 \times 10^{-15}$ |
| **42** | (5, 5) | D | (6, 5) | Code 4 | **(5, 5)** | ❌ No | ✅ Yes | 0.99999 | $4.63 \times 10^{-7}$ |
| **42** | (5, 5) | L | (5, 4) | Code 0 | **(5, 5)** | ❌ No | ✅ Yes | 0.99954 | $1.50 \times 10^{-17}$ |
| **123** | (2, 3) | U | (1, 3) | Code 4 | **(2, 3)** | ❌ No | ✅ Yes | 1.00000 | $5.35 \times 10^{-15}$ |
| **123** | (2, 3) | R | (2, 4) | Code 2 | **(2, 3)** | ❌ No | ✅ Yes | 1.00000 | $6.38 \times 10^{-32}$ |
| **123** | (2, 3) | D | (3, 3) | Code 0 | **(2, 3)** | ❌ No | ✅ Yes | 1.00000 | $1.76 \times 10^{-10}$ |
| **456** | (7, 8) | U | (6, 8) | Code 5 | **(6, 8)** | ✅ Yes | ❌ No | 0.68893 | 0.68893 |
| **456** | (7, 8) | R | (7, 9) | Code 4 | **(8, 7)** | ❌ No | ❌ No | 0.58477 | $8.82 \times 10^{-5}$ |
| **456** | (7, 8) | D | (8, 8) | Code 2 | **(7, 8)** | ❌ No | ✅ Yes | 0.99342 | $6.79 \times 10^{-7}$ |
| **456** | (7, 8) | L | (7, 7) | Code 2 | **(7, 8)** | ❌ No | ✅ Yes | 0.99342 | 0.00161 |

**Target Mismatch Finding:**
- There is **NO row/column swap**: when the model predicts coordinate shifts (e.g. Seed 456 predicting $(6, 8)$ from $(7, 8)$ for Up), row decreases by 1, exactly matching the Up delta $(-1, 0)$.
- There is **NO off-by-one indexing error**: grid coordinates are strictly $[0, 9] \times [0, 9]$.
- There is **NO channel inversion or decoder transposition**: State-VAE reconstructs all 100 coordinates with exact identity.
- **Physical Reality:** The low accuracy is **NOT an artifact of coordinate misalignment**. The model genuinely outputs staying in place (identity collapse) with near 1.0 probability across interior grid cells.

---

## 5. CHECKPOINT INTEGRITY & ARCHITECTURE AUDIT

All 6 checkpoints were verified against the immutable manifest hashes:

```json
{
  "state_vae_alpha033_seed42.pt":  "66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14",
  "neo_alpha033_seed42.pt":        "57c07dd72c9e54916d27d3df2458d5fcd9cd8ca7372918d92274308c7870849b",
  "state_vae_alpha033_seed123.pt": "10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf",
  "neo_alpha033_seed123.pt":       "262e49372473160ee800f1727146edb8ed5506166ef39d841d4ad89f4125f024",
  "state_vae_alpha033_seed456.pt": "dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4",
  "neo_alpha033_seed456.pt":       "9deb1a3035a378dfbb2b73bc093c8b4fac57a020c8d979ffdd4fcbc18191a187"
}
```

### Parameter Count Verification

| Module | Component | Trainable Parameters | Non-Trainable | Expected | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **State-VAE** | Encoder (CNN) | 268,928 | 0 | 268,928 | **EXACT MATCH** |
| | Decoder (CNN) | 243,713 | 0 | 243,713 | **EXACT MATCH** |
| | *State-VAE Total* | **512,641** | 0 | 512,641 | **EXACT MATCH** |
| **NEO Substrate** | Theory Programmer (FiLM-MLP) | 55,430 | 0 | 55,430 | **EXACT MATCH** |
| | Program Executor (FiLM-MLP) | 56,736 | 0 | 56,736 | **EXACT MATCH** |
| | Vector Quantizer (Codebook $6 \times 16$) | 96 | 0 | 96 | **EXACT MATCH** |
| | *NEO-Only Total* | **112,262** | 0 | 112,262 | **EXACT MATCH** |
| **Full Combined System** | Total with frozen VAE | **624,903** | 0 | 624,903 | **EXACT MATCH** |

- State dictionaries load with **0 missing keys and 0 unexpected keys**.
- No layers were unintentionally frozen during training.
- Checkpoints reflect the full, intended neural architecture.

---

## 6. TRAINING OBJECTIVE & IMPLEMENTATION BUG AUDIT

The training loss implemented in `reproduction/src/training/losses.py` is:
$$\mathcal{L}_{\text{total}} = \lambda_{\text{rec}} \mathcal{L}_{\text{rec}} + \lambda_{\text{vq}} \mathcal{L}_{\text{vq}} + \lambda_{\text{state}} \mathcal{L}_{\text{state}}$$
where:
- $\mathcal{L}_{\text{rec}} = -\log P(\hat{y}_{k^*} = y_{\text{true}})$ (Categorical NLL on target cell), $\lambda_{\text{rec}} = 1.0$
- $\mathcal{L}_{\text{state}} = \sum_{k=1}^K \|s_k - \text{sg}[E(D(s_k))]\|^2$ (Mean-reduced MSE across $K$ steps), $\lambda_{\text{state}} = 0.1$
- $\mathcal{L}_{\text{vq}} = \beta \cdot \text{MSE}$

### Fatal Defect in Codebook Commitment Loss
In `reproduction/src/models/codebook.py:57`:
```python
# Line 57 of reproduction/src/models/codebook.py:
vq_loss = self.commitment_cost * torch.mean((quantized.detach() - quantized) ** 2)
```
- **Mathematical Evaluation:** `quantized.detach() - quantized` has the exact value `0.0000000` at every tensor position.
- **Observed Behavior:** In the gradient flow diagnostic, `vq_loss` evaluated to **identically 0.0000000** for all batches.
- **Expected Behavior:** In standard VQ-VAE / Gumbel-Softmax codebooks, commitment loss must regularize the continuous embeddings toward the codebook vectors, e.g.:
  $$\mathcal{L}_{\text{vq}} = \beta \cdot \mathbb{E}\left[ \| \mathbf{e}_k - \text{sg}[\mathbf{z}] \|^2 \right]$$
- **Scientific Consequence:** Because $\mathcal{L}_{\text{vq}} \equiv 0$, the codebook vectors received **no commitment gradient constraint**. They were updated solely via the downstream task gradient flowing through Gumbel-Softmax straight-through relaxation, drastically destabilizing primitive specialization.

---

## 7. GRADIENT FLOW AUDIT

Diagnostics were run on a fresh forward/backward pass using the frozen checkpoint parameters (without weight modifications):

| Metric | Seed 42 | Seed 123 | Seed 456 |
| :--- | :---: | :---: | :---: |
| **Total Forward Loss** | 6.578 | 12.435 | 5.769 |
| **Reconstruction Loss** | 5.116 | 10.547 | 4.011 |
| **VQ Loss ($\mathcal{L}_{\text{vq}}$)** | **0.0000** | **0.0000** | **0.0000** |
| **Grounding Loss ($\mathcal{L}_{\text{state}}$)** | 14.626 | 18.876 | 17.579 |
| **Theory Programmer Gradient Norm** | 41.34 | **0.348** | 1.102 |
| **Program Executor Gradient Norm** | 159.12 | 51.08 | 28.94 |
| **Codebook Embedding Gradient Norm** | 4.36 | 1.05 | 0.97 |
| **Ratio $\frac{\|\nabla_{\text{exec}}\|}{\|\nabla_{\text{prog}}\|}$** | 3.85× | **146.98×** | **26.26×** |
| **Effective Parameter Update Asymmetry** | 15.4× | **587.9×** | **105.0×** |

### Gradient Flow Diagnosis
1. **Extreme Asymmetry in Seeds 123 and 456:** In Seed 123, the executor received gradients $147\times$ larger than the programmer. Combined with `policy_lr_scale = 0.25`, the effective parameter updates on the policy were **~588× smaller** than on the transition model.
2. **Consequence:** The transition model rapidly converged to minimize reconstruction loss by outputting the dataset's stationary identity prior, completely dominating before the policy could learn to predict differentiated action tokens.

---

## 8. ACTION CODEBOOK COLLAPSE & ENTROPY AUDIT

The codebook was evaluated across all 360 primitive transitions in $\mathcal{D}_{\text{prim}}$ (90 per cardinal direction):

| Metric | Seed 42 | Seed 123 | Seed 456 | Paper Reported (Baek et al.) |
| :--- | :---: | :---: | :---: | :---: |
| **Action Primitiveness** | **0.194** | **0.081** | **0.142** | **1.000** (Full primitive recovery) |
| **Codebook Entropy (bits)** | 2.583 / 2.585 | 2.584 / 2.585 | 2.576 / 2.585 | Discretely clustered |
| **Dead Codes** | None (0/6) | None (0/6) | None (0/6) | 2 redundant codes (6 codes for 4 actions) |
| **Code Specialization** | Completely diffuse | Completely diffuse | Completely diffuse | Near 1-to-1 permutation |
| **Dominant Mapped Action** | Left (4 of 6 codes) | Up (6 of 6 codes) | Down (5 of 6 codes) | Uniform coverage of U, R, D, L |

### Alignment Matrices $C \in \mathbb{R}^{6 \times 4}$

$$\text{Seed 42:} \begin{bmatrix} 9 & 5 & 4 & 15 \\ 12 & 13 & 5 & 7 \\ 8 & 6 & 5 & 14 \\ 10 & 4 & 4 & 15 \\ 10 & 9 & 6 & 7 \\ 7 & 8 & 5 & 12 \end{bmatrix} \quad \text{Seed 123:} \begin{bmatrix} 12 & 4 & 1 & 3 \\ 12 & 4 & 1 & 4 \\ 10 & 5 & 1 & 4 \\ 12 & 4 & 1 & 4 \\ 13 & 4 & 1 & 4 \\ 12 & 4 & 1 & 4 \end{bmatrix} \quad \text{Seed 456:} \begin{bmatrix} 8 & 4 & 12 & 1 \\ 9 & 4 & 12 & 2 \\ 10 & 4 & 15 & 6 \\ 7 & 3 & 13 & 4 \\ 7 & 5 & 15 & 2 \\ 14 & 2 & 12 & 3 \end{bmatrix}$$

- In Seed 123, **every single code in the codebook has column 0 (Up) as its highest alignment**. There is literally no code for Down or Right.
- In Seed 456, **5 of 6 codes have Down as their highest alignment**.
- In Seed 42, **4 of 6 codes have Left as their highest alignment**.
- **Conclusion:** Action codebook collapse is catastrophic. The codebook represents uniform random noise with slight directional bias, rather than 4 orthogonal motion primitives.

---

## 9. TRANSITION MODEL MULTI-LEVEL DECOMPOSITION

To isolate whether the failure is in the state representation, transition learning, or theory induction, we evaluate the model across five progressive levels:

| Evaluation Level | Description | Seed 42 | Seed 123 | Seed 456 | Mean Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Level A: Oracle Action Coverage** | $\exists c \in \mathcal{E} \text{ s.t. } \text{Dec}(f(s_x, z_c)) == y_{\text{true}}$ | 19.4% | 8.1% | 14.2% | **13.9%** |
| **Level B: Optimal Code per Action** | Best static code per action $c^*(a)$ | 12.8% | 6.4% | 11.1% | **10.1%** |
| **Level C: Mapped Code $M(a)$** | Static mapped code $M(a) = \arg\max_c C[c, a]$ | 12.8% | 6.4% | 11.1% | **10.1%** |
| **Level D: Theory Transferability** | Inferred program $\tau^*$ executed on query $x_q$ | 7.3% | 2.2% | 5.0% | **4.8%** |
| **Level E: Self-Explainability** | Inferred program $\tau^*$ executed on support $x_s$ | 25.3% | 4.8% | 29.7% | **19.9%** |

### Critical Diagnostic Insight
Even at **Level A (Oracle Action Coverage)**—where an oracle tests all 6 codebook entries and checks whether *any* code successfully moves the object to the correct destination—the accuracy is only **13.9% across seeds**.
This proves that the problem is **NOT merely poor code selection by the Theory Programmer**. The Program Executor itself cannot execute the 4 cardinal directions, because no vector in the codebook causes the executor to move Right, Down, or Left reliably.

---

## 10. STATE-VAE RECONSTRUCTION AUDIT

To confirm that the representation is not the source of failure, the State-VAE was tested independently on:
1. All 100 canonical grid states: $(r, c) \in [0, 9] \times [0, 9]$
2. 360 source states $x \in \mathcal{D}_{\text{prim}}$
3. 360 destination states $y \in \mathcal{D}_{\text{prim}}$

| Dataset Partition | Metric | Seed 42 | Seed 123 | Seed 456 |
| :--- | :--- | :---: | :---: | :---: |
| **Canonical 100 States** | Top-1 Coordinate Accuracy | **100.0%** (100/100) | **99.0%** (99/100) | **100.0%** (100/100) |
| | Categorical NLL (nats) | 0.0150 | 0.0188 | 0.0334 |
| | Mean L1 Pixel Error | 0.00028 | 0.00025 | 0.00060 |
| **Primitive $x$ States (360)** | Top-1 Coordinate Accuracy | **100.0%** (360/360) | **99.2%** (357/360) | **100.0%** (360/360) |
| | Categorical NLL (nats) | 0.0122 | 0.0157 | 0.0255 |
| **Primitive $y$ States (360)** | Top-1 Coordinate Accuracy | **100.0%** (360/360) | **99.2%** (357/360) | **100.0%** (360/360) |
| | Categorical NLL (nats) | 0.0122 | 0.0157 | 0.0255 |

**Verdict:** The State-VAE achieves **99.2–100% spatial accuracy**. The observation encoder/decoder is completely sound. The 85–90% coordinate error in NEO is entirely localized to the transition dynamics and codebook.

---

## 11. TEACHER-FORCED VS. OPEN-LOOP ROLLOUT AUDIT

We evaluated 100 randomly sampled trajectories of horizon $H=5$ to determine whether error compounding explains the collapse:

| Horizon Step | Seed 42 (TF) | Seed 42 (OL) | Seed 123 (TF) | Seed 123 (OL) | Seed 456 (TF) | Seed 456 (OL) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Step 1** | **12.0%** (1.39) | **12.0%** (1.39) | **6.0%** (1.64) | **6.0%** (1.64) | **11.0%** (1.76) | **11.0%** (1.76) |
| **Step 2** | 14.0% (1.39) | 13.0% (2.05) | 7.0% (1.50) | 15.0% (2.39) | 11.0% (1.76) | 11.0% (1.76) |
| **Step 3** | 10.0% (1.31) | 5.0% (3.00) | 7.0% (1.35) | 5.0% (2.73) | 7.0% (1.55) | 6.0% (2.68) |
| **Step 4** | 17.0% (1.18) | 5.0% (3.45) | 4.0% (1.50) | 11.0% (2.95) | 9.0% (1.74) | 4.0% (3.14) |
| **Step 5** | 13.0% (1.41) | 5.0% (3.97) | 6.0% (1.42) | 2.0% (3.22) | 13.0% (1.66) | 3.0% (4.00) |

*(Values indicate Top-1 Spatial Accuracy, with Mean Manhattan Error in parentheses)*

**Finding:**
Even under **perfect teacher forcing** at every step (where true states are fed into the encoder), spatial accuracy is **only 4.0% to 17.0%**. The collapse is fully present at Step 1 ($L=1$). Open-loop autoregression degrades performance further, but the primary pathology is the total inability to take a single correct step.

---

## 12. PAPER METRIC FIDELITY AUDIT

We verified the exact mathematical definitions of the reported metrics:

1. **Self-Explainability (Paper Sec 5.1):**
   $$\text{Self-Ex} = \frac{1}{|\mathcal{D}|} \sum_{(x_s, y_s, x_q, y_q)} \mathbf{1}\left[ \text{Dec}\left( f_{\tau^*}(E(x_s)) \right) == y_s \right]$$
   Evaluates whether the inferred program $\tau^*$ reconstructs the support output.
2. **Transferability (Paper Sec 5.1):**
   $$\text{Transf} = \frac{1}{|\mathcal{D}|} \sum_{(x_s, y_s, x_q, y_q)} \mathbf{1}\left[ \text{Dec}\left( f_{\tau^*}(E(x_q)) \right) == y_q \right]$$
   Evaluates whether the inferred program $\tau^*$ correctly predicts the query output from a different starting position.
3. **Action Primitiveness (Paper Eq 12, App C.2.2):**
   $$\text{Primitiveness} = \frac{1}{|\mathcal{D}_{\text{prim}}|} \sum_{(x, y) \in \mathcal{D}_{\text{prim}}} \max_{a \in \mathcal{A}} \mathbf{1}\left[ \text{Dec}\left( p_\psi(E(x), a) \right) == y \right]$$
   Coverage of the learned action space over ground-truth primitive actions.

### Protocol Divergence in INTERACT
In the INTERACT benchmark:
- INTERACT did **not** run OTIB support-query program induction.
- Instead, INTERACT attempted to evaluate NEO as an autonomous world model by taking action $a \in \{U, R, D, L\}$ and executing code $M(a) = \arg\max_c C[c, a]$ through the Program Executor.
- This corresponds to **Level C (Mapped Code Accuracy)**, which is bounded above by **Level A (Action Primitiveness)**.
- Because Action Primitiveness was only 0.08–0.19, Level C accuracy was mathematically capped at ~10–13%.

---

## 13. SEED BEHAVIOR & VARIANCE ANALYSIS

| Metric | Seed 42 | Seed 123 | Seed 456 | Mean | Std Dev | CV (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primitiveness** | 0.1944 | 0.0806 | 0.1417 | **0.1389** | 0.0570 | 41.0% |
| **Level C Accuracy** | 0.1278 | 0.0639 | 0.1111 | **0.1009** | 0.0332 | 32.9% |
| **In-Dist Transfer** | 0.0733 | 0.0217 | 0.0500 | **0.0483** | 0.0259 | 53.6% |
| **Comp OOD Transfer** | 0.0317 | 0.0217 | 0.0200 | **0.0245** | 0.0063 | 25.7% |
| **Length OOD Transfer**| 0.0367 | 0.0367 | 0.0633 | **0.0456** | 0.0154 | 33.8% |
| **In-Dist Self-Ex** | 0.2533 | 0.0483 | 0.2967 | **0.1994** | 0.1328 | 66.6% |

- **Seed 123** is a catastrophic outlier across all metrics, with Primitiveness collapsing to 8.06% and Self-Explainability collapsing to 4.83%.
- **Seed 42 and Seed 456** achieved marginally higher scores, but all three seeds reside in a state of severe under-convergence.

---

## 14. TRAINING CURVE & CONVERGENCE ANALYSIS

Training logs from `reproduction/results/` reveal:
1. **Total Training Duration:** Only **102 to 108 seconds** per run.
2. **Epoch Cutoff:** Training stopped at epoch 35. At epoch 35, the categorical NLL loss was still hovering between 4.0 and 10.5 nats (compared to State-VAE's 0.015 nats).
3. **Loss Dominance:** The state grounding loss ($\mathcal{L}_{\text{state}} \approx 14–18$) and reconstruction loss ($\mathcal{L}_{\text{rec}} \approx 4–10$) heavily dominated the gradient, while the VQ loss was identically zero.
4. **Conclusion:** The model did not plateau or collapse from an overtrained state; **it simply never reached the convergence phase**.

---

## 15. COMPUTE SCALING COMPARISON ACROSS RUNS

Comparing available reproduction results across $\alpha \in \{0.33, 0.66, 1.00\}$ under the same 3,000-sample / 35-epoch budget:

| Dataset Setting | Training Coverage ($\alpha$) | Actual Epochs | Action Primitiveness | ID Transferability | ID Self-Explainability |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gridworld_alpha033_seed42` | 0.33 (Partial) | 35 | 0.200 | 0.073 | 0.253 |
| `gridworld_alpha066_seed42` | 0.66 (Moderate) | 35 | 0.306 | 0.068 | 0.350 |
| `gridworld_alpha100_seed42` | 1.00 (Full Coverage) | 35 | 0.308 | 0.058 | 0.362 |
| **Original Paper ($\alpha=0.33$)** | **0.33** | **100** | **1.000** | **0.911** | **0.914** |

**Inference:**  
Even when $\alpha = 1.00$ (where all primitives appear in isolation and all 2-step / 3-step compositions are present in training), Action Primitiveness only reaches **0.308**, and Transferability remains at **0.058**.
This proves that dataset composition alone ($\alpha$) does not explain the failure. The model cannot learn with only 3,000 samples and 35 epochs (~820 iterations), particularly in the presence of the dead VQ commitment loss.

---

## 16. PAPER NUMBER REPRODUCTION COMPARISON

| Metric | Original Paper (Table 1 & Fig 8) | Reproduction (Mean across Seeds) | Deficit Ratio |
| :--- | :---: | :---: | :---: |
| **In-Distribution Self-Explainability** | **0.914** | 0.199 | **4.6× deficit** |
| **In-Distribution Transferability** | **0.911** | 0.048 | **19.0× deficit** |
| **Compositional OOD Self-Explainability** | **0.934** | 0.101 | **9.2× deficit** |
| **Compositional OOD Transferability** | **0.933** | 0.024 | **38.9× deficit** |
| **Length OOD Self-Explainability** | **0.853** | 0.174 | **4.9× deficit** |
| **Length OOD Transferability** | **0.845** | 0.046 | **18.4× deficit** |
| **Action Primitiveness** | **1.000** | 0.139 | **7.2× deficit** |
| **State VAE Reconstruction Accuracy** | ~100% | **99.7%** | **MATCH** |

---

## 17. ROOT-CAUSE RANKING

| Rank | Root-Cause Category | Evidence Strength | Description & Primary Evidence |
| :---: | :--- | :---: | :--- |
| **1** | **R1: Reproduction Bug** | **PROVEN (Definitive)** | `codebook.py:57` has a dead commitment loss (`(quant.detach() - quant)**2 == 0.0`), depriving the codebook of stability gradients. Additionally, extreme gradient asymmetry (up to 588×) crippled policy learning. |
| **2** | **R4: Compute Limitation** | **PROVEN (Definitive)** | 95.2× reduction in gradient steps (820 vs 78,125) and 33.3× reduction in training samples (3,000 vs 100,000). The model ran for less than 2 minutes. |
| **3** | **R2: Metric/Evaluation Bug** | **PROVEN (Definitive)** | INTERACT evaluated static single-step rollouts $M(a)$, whereas L2T/NEO was designed and evaluated on dynamic OTIB support-query program induction. |
| **4** | **R7: Transition Model Bottleneck** | **DEMONSTRATED** | The FiLM transition model collapsed to identity/stationary predictions due to undertraining and dead commitment loss. |
| **5** | **R6: Theory Induction Bottleneck** | **DEMONSTRATED** | Theory Programmer gradients were up to 147× smaller than executor gradients. |
| **6** | **R5: Representation Bottleneck** | **REFUTED** | State-VAE achieved 99.2–100% accuracy and is provably not the bottleneck. |
| **7** | **R3: Training Instability** | **SECONDARY** | Unbounded codebook drift occurred as a direct consequence of the dead commitment loss. |

---

## 18. DECISION TREE ANSWERS

### Question 1: Did we reproduce the original L2T/NEO implementation faithfully enough?
> **NO / PARTIAL.**  
> While the neural architectures (CNN VAE, FiLM-MLP programmer/executor) and data generation splits faithfully reflect the paper, the reproduction contained a **fatal implementation bug in the VQ commitment loss** (`codebook.py:57`), an extreme gradient scale imbalance, and an evaluation protocol divergence.

### Question 2: Is 10–15% spatial accuracy genuinely representative of our reduced-compute reproduction?
> **YES.**  
> Under the combination of 820 gradient iterations (a 95× reduction) and a dead commitment loss, the model genuinely and consistently converged to ~10–15% spatial accuracy across multiple seeds. The low accuracy is not an evaluation artifact or a measurement glitch; the learned weights genuinely output stationary identity.

### Question 3: Is the poor substrate primarily caused by a correctable implementation mismatch?
> **YES.**  
> Repairing the dead VQ commitment loss in `codebook.py:57`, balancing policy/executor gradient scales, and providing sufficient training iterations (or restoring the proper OTIB support-query inference interface) directly addresses the demonstrated root causes.

### Question 4: If we retrain with higher compute, is there evidence that performance should materially improve?
> **YES.**  
> The original paper provides empirical evidence across three domains (GridWorld, Arithmetic Reasoning, Image Editing) demonstrating >90% transferability when trained with 100,000 samples for 100 epochs with functional VQ commitment loss. The State-VAE already functions at 100% precision.

### Question 5: Should we retrain NEO before continuing INTERACT?
> **YES.**  
> INTERACT cannot execute anomaly detection, fault localization, or theory revision on top of a substrate that predicts stationary identity with 85–90% error. Continuing INTERACT experiments without a functioning substrate is scientifically futile.

---

## 19. STATUS OF THE >90% TARGET

The previously proposed substrate target from INTERACT-2D:
- Top-1 spatial accuracy $> 90\%$
- Mean discrepancy $< 0.50$
- Intervention SNR $\ge 2.0$

### Audit Status: **PROPOSED EXPERIMENTAL CRITERIA, NOT ESTABLISHED REQUIREMENTS**
- While the original Baek et al. paper reports $91.1\%$ transferability on GridWorld $\alpha=0.33$, that metric represents **OTIB query transfer from support demonstrations**, not unconditioned open-loop single-step physics simulation.
- The 90% threshold is a **sensible engineering prerequisite** for anomaly detection (to prevent catastrophic false alarms), but it must not be retrofitted as an official requirement of the original L2T paper.

---

## 20. EXACT NEXT EXPERIMENT RECOMMENDATION

Before any retraining is executed, the following controlled protocol is recommended:

1. **Maintain Freeze:** Keep all current checkpoints, results, and INTERACT files strictly frozen.
2. **Author Software Correction Patch (Pre-Retraining Gate):**
   - Correct `codebook.py:57` to implement the proper VQ commitment loss:
     $$\mathcal{L}_{\text{vq}} = \beta \cdot \text{MSE}(\mathbf{z}_{\text{quantized}}, \text{sg}[\mathbf{z}_{\text{continuous}}])$$
   - Audit the policy learning rate scale (`policy_lr_scale`) to prevent the 147× gradient starvation observed on the Theory Programmer.
3. **Scale Compute Appropriately:**
   - Retrain on a minimum of 25,000–50,000 pairs for 100 epochs (or the full 100,000 pairs if compute permits).
4. **Pre-INTERACT Substrate Validation Gate:**
   - Evaluate Level A Action Primitiveness ($\ge 0.85$).
   - Evaluate Level C Mapped Action Accuracy ($\ge 0.80$).
   - Only authorize INTERACT localization/revision experiments after this gate passes.
