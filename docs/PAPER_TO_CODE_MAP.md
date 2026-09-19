# Paper-to-Code Concept Mapping

This document establishes the precise correspondence between the theoretical formulations in *"Learning to Theorize the World from Observation"* (Baek et al., ICML 2026) and our authoritative reproduction layer.

| Paper Concept | Mathematical Notation | Reproduction Module / Symbol | Description & Implementation Details |
| :--- | :--- | :--- | :--- |
| **Phenomenon** | $(x, y)$ | `src/data/gridworld.py:Phenomenon` | Source observation $x$ and target observation $y$ related by hidden program $\tau$ |
| **Ground-Truth Primitive** | $g \in \mathcal{G} = \{U, D, L, R\}$ | `src/data/gridworld.py:MOTIONS` | Four atomic movements on a $10 \times 10$ grid (`move_up`, `move_down`, `move_left`, `move_right`) |
| **Latent Theory / Program** | $\tau = (z_{i_1}, \dots, z_{i_K})$ | `src/models/neo.py:Program` | An ordered sequence of discrete primitive tokens $z_{i_k} \in \mathcal{E}$ |
| **Observation Space** | $\mathcal{X}$ | `torch.Tensor` $(B, 1, 10, 10)$ | $10 \times 10$ grid representation with single object position |
| **Latent State Space** | $s_k \in \mathbb{R}^{32}$ | `torch.Tensor` $(B, 32)$ | Grounded continuous latent state manifold |
| **State Encoder** | $E_\theta(x)$ | `src/models/state_vae.py:StateEncoder` | CNN mapping grid observation $x \to s_1 \in \mathbb{R}^{32}$ |
| **State Decoder** | $D_\theta(s)$ | `src/models/state_vae.py:StateDecoder` | CNN / ConvTranspose mapping latent $s \to \hat{x} \in \mathbb{R}^{1 \times 10 \times 10}$ |
| **State VAE Pretraining** | $\mathcal{L}_\text{recon} + \beta \mathcal{L}_\text{KL}$ | `src/models/state_vae.py:StateVAE` | VAE with $\beta = 10^{-5}$ as specified in Table 12 |
| **Theory Programmer** | $q_\phi(z_k \mid s_k, s_y)$ | `src/models/networks.py:TheoryProgrammer` | FiLM-MLP conditioning on current $s_k$ and target $s_y$ to predict code logits |
| **Primitive Vocabulary** | $\mathcal{E} = \{e_1, \dots, e_{M'}\}$ | `src/models/codebook.py:VectorQuantizer` | Codebook with $M'=6$ (NEO) or $M'=36$ (Baselines / Ablation) in $\mathbb{R}^{16}$ |
| **Transition Model** | $f_\theta(s_k, z_k)$ | `src/models/networks.py:ProgramExecutor` | FiLM-MLP conditioning state $s_k$ with primitive code $z_k$ to produce $s_{k+1}$ |
| **MDL Adaptive Length** | $k^* = \arg\min_k \lambda_\text{MDL}^k \ell(y, \hat{y}_k)$ | `src/training/losses.py:select_mdl_length` | Minimum description length selection with penalty $\lambda_\text{MDL} = 0.95$ |
| **Reconstruction Loss** | $\ell(y, D_\theta(s_{k^*}))$ | `src/training/losses.py:reconstruction_loss` | BCE / MSE loss computed strictly at MDL-selected step $k^*$ |
| **State Grounding Loss** | $\mathcal{L}_\text{state} = \sum_k \|s_k - \text{sg}[E(D(s_k))]\|^2$ | `src/training/losses.py:state_grounding_loss` | Consistency cycle anchoring intermediate states to observation manifold |
| **Vector Quantization Loss** | $\mathcal{L}_\text{VQ}$ | `src/models/codebook.py:VectorQuantizer` | Commitment loss $\|z_e - \text{sg}[e]\|^2 + \beta \|e - \text{sg}[z_e]\|^2$ with Gumbel annealing |
| **Greedy Inference** | Algorithm 2 | `src/evaluation/evaluator.py:evaluate_greedy` | Greedy rollout on support $(x_s, y_s)$, program extraction, query execution on $x_q$ |
| **Test-Time Scaling (NEO-S)** | Algorithm 3 (select@$B$) | `src/evaluation/tts.py:select_at_b` | $B$ sampled trajectories, support filter, majority vote, query execution |
| **Discrete Monolithic Baseline** | Disc-Mono | `src/models/baselines.py:DiscreteMonolithic` | Single-step conditional VQ-VAE with $|\mathcal{E}|=36$ codes |
| **Continuous Monolithic Baseline** | Cont-Mono | `src/models/baselines.py:ContinuousMonolithic` | Single-step continuous $\beta$-VAE ($z \in \mathbb{R}^{16}$) |
| **Optimization Baseline** | Cont-Mono-Opt | `src/models/baselines.py:ContMonoOpt` | Test-time gradient optimization (5 steps, $\eta=0.1$) on latent $z$ |
| **Self-Explainability** | $d(\hat{y}_s, y_s) == 1.0$ | `src/evaluation/metrics.py:compute_self_explain` | Exact match indicator between predicted support output and target $y_s$ |
| **Transferability** | $d(\hat{y}_q, y_q) == 1.0$ | `src/evaluation/metrics.py:compute_transferability` | Exact match indicator between predicted query output and target $y_q$ |
| **Action Primitiveness** | $\frac{1}{|\mathcal{D}_\text{prim}|} \sum \max_a \mathbf{1}[\hat{y}_a = y]$ | `src/evaluation/metrics.py:compute_primitiveness` | Coverage of learned codebook over atomic oracle transformations |
| **Code-Primitive Alignment** | $C_{i,j} = \sum_n \mathbf{1}[\mathcal{M}(z_i, x_n, y_n^{a_j}, a_j)]$ | `src/evaluation/metrics.py:compute_alignment_matrix` | Confusion / assignment matrix mapping each learned code to oracle primitive |
| **Anchor Programs** | `UUU, DDD, LLL, RRR` | `src/data/gridworld.py:ANCHORS` | Required programs always present in training to ensure basis coverage |
| **Dataset Complexity $\alpha$** | $\alpha \in \{0.33, 0.66, 1.00\}$ | `src/data/gridworld.py:SPLITS` | Fraction of remaining short programs in training; controls primitive visibility |
| **Compositional OOD** | Held-out 1–3 step programs | `src/data/gridworld.py:get_split_programs` | Programs composed of known primitives never observed together |
| **Length OOD** | 4–8 step programs | `src/data/gridworld.py:generate_length_ood` | Programs longer than any training instance ($K_\text{eval} = 10$) |
