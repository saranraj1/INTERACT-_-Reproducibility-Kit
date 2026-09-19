# Research Extension Gap Report: L2T/NEO vs. Interventions, Mechanism Shifts, and Theory Revision

This report evaluates the scientific boundary between the published **Learning-to-Theorize (L2T)** paradigm / **Neural Theorizer (NEO)** (Baek et al., ICML 2026) and the proposed research extension on **interventions, mechanism shifts, and theory revision**.

---

## Part 1: Deep Inspection of the Theory Representation (Section 16)

### Question 1: What exactly is a “theory” in NEO?
In NEO, a theory $\tau$ is formalized as an **ordered sequence of discrete latent tokens** $\tau = (z_{i_1}, z_{i_2}, \dots, z_{i_{k^*}})$, where each $z_{i_k} \in \mathcal{E}$ is an embedding vector drawn from a discrete learned codebook $\mathcal{E} = \{e_1, \dots, e_{M'}\}$. The length $k^*$ is selected adaptively via the Minimum Description Length (MDL) principle.

### Question 2: Is it executable?
**Yes.** The theory is executable via the shared Markov transition network (program executor) $f_\theta(s_k, z_{i_k})$. Given an initial observation $x$ encoded as $s_1 = E_\theta(x)$, the program is executed sequentially:
$$s_{k+1} = f_\theta(s_k, z_{i_k}), \quad \hat{y} = D_\theta(s_{k^*+1}).$$

### Question 3: Does the theory represent mechanisms or merely transition patterns?
The theory represents **operational transition operators** (learned transformations on the latent state manifold). In OTIB-GridWorld and OTIB-Arithmetic, these operators behave like atomic algebraic actions (e.g., spatial coordinate offsets $(\Delta r, \Delta c)$ or multiplicative factors $\times p$). However, they do **not** represent structural causal models (SCMs), structural equations, or parameterized physical laws with explicit invariant conditions.

### Question 4: Can the learned theory be executed on states outside the observation distribution?
**Partially.** Because the transition operator $f_\theta$ and state manifold $E_\theta, D_\theta$ are neural networks trained with a State Grounding loss $\mathcal{L}_\text{state}$, execution remains stable on states reachable within the grid manifold, including states seen only in compositional OOD or length OOD splits. However, if executed on states severely out of distribution (e.g., grids with obstacles, different topologies, or altered dimensions), neural extrapolation is not guaranteed.

### Question 5: Does the existing implementation support interventions?
**No, not in the causal or environmental sense.** The authors use the word *"intervention"* in Section 3.5 and Section 5.6 to refer to **overriding the theory programmer's argmax selection** during test-time sampling (i.e. replacing $z_k$ with an alternative sampled codebook vector). There is **no mechanism to intervene on the environment, change transition rules, or apply Pearl's $do(\cdot)$ operator**.

### Question 6: Does OTIB contain any intervention-based evaluation already?
**No.** OTIB contains three evaluation protocols:
1. *In-Distribution (ID)*
2. *Compositional OOD* (held-out combinations of atomic primitives)
3. *Length OOD* (longer programs of 4–8 steps)
None of these protocols alters environment mechanisms, introduces interventions, or evaluates counterfactual queries.

### Question 7: Does the theory explicitly distinguish state variation from mechanism variation?
**No.** NEO encodes state variation through the latent continuous vector $s \in \mathbb{R}^{32}$ and mechanism variation through the discrete code sequence $\tau$. However, there is no structural decomposition separating invariant physical mechanisms from background state covariates or contextual parameters.

### Question 8: What happens when the learned theory makes an incorrect prediction?
The theory produces an erroneous output $\hat{y}$. In the existing static framework, there is **no error-driven feedback loop**. If $\hat{y}_q \ne y_q$, the failure is logged, but the model has no procedure to localize the error.

### Question 9: Does NEO revise its theory?
**No.** NEO does not perform online theory revision. Once trained, the weights $\theta, \phi$ and codebook $\mathcal{E}$ are frozen. At test time, if a theory fails on a query, it is not updated. Test-time search (NEO-S) evaluates multiple candidates on the *support* pair, but never updates the theory when presented with new evidence from the *query*.

### Question 10: Can the learned theory be inspected/interpreted directly?
**Conditionally.** In the published paper with 100,000 training pairs, each row of the Code-Primitive Alignment Matrix $C \in \mathbb{R}^{|\mathcal{Z}| \times |\mathcal{A}|}$ aligns one-to-one with an oracle primitive. However, under reduced-compute budgets (such as our 3,000-sample CPU reproduction), codebook vectors exhibit partial collapse and directional entanglement, diminishing direct interpretability.

---

## Part 2: Critical Novelty & Keyword Check (Section 17)

An exhaustive search of `main_arxiv.tex` was conducted for terms relating to causality and interventions:

| Keyword | Occurrences in Paper | Usage Context in L2T | Overlap with Proposed Extension? |
| :--- | :---: | :--- | :--- |
| `intervention` | 2 | Refers strictly to **manual override of primitive selection** in the latent sampler during search: *"inference permits explicit intervention by overriding the theory programmer's primitive selection"* (line 396, line 122). | **None.** Used as a synonym for search sampling, not environmental or causal intervention. |
| `interventional` | 0 | Not present. | **None.** |
| `counterfactual` | 1 | Refers to exploratory unrolls in latent space during test-time search: *"enabling exploration of counterfactual execution traces"* (line 397). | **None.** |
| `mechanism shift` | 0 | Not present. | **None.** |
| `mechanism change` | 0 | Not present. | **None.** |
| `causal intervention` | 0 | Not present. | **None.** |
| `do-operator` | 0 | Not present. | **None.** |
| `rule change` | 0 | Not present. | **None.** |
| `theory revision` | 0 | Not present. | **None.** |
| `theory update` | 0 | Not present. | **None.** |
| `online theory learning`| 0 | Not present. | **None.** |

---

## Part 3: Extension Gap Report (Section 18)

### A. What L2T already solves
1. Discovery of discrete operations from raw, unannotated before-and-after observation pairs $(x, y)$.
2. Explanation of novel phenomena as compositions of learned primitives (compositional generalization under partial support coverage $\alpha < 1.0$).
3. Length generalization via autoregressive transition unrolling beyond training horizon ($K=4 \to K=10$).
4. Adaptive explanation length selection using the Minimum Description Length (MDL) principle.
5. Test-time search over candidate theories via sampling and majority voting (NEO-S).

### B. What L2T partially solves
1. Disentanglement of primitive codes when individual primitives are never observed in isolation (achieved via anchor compositions and state grounding).
2. Grounded state execution (intermediate states are constrained to lie on the observation manifold via $\mathcal{L}_\text{state}$).

### C. What L2T explicitly does NOT evaluate
1. **Unseen Interventions on Dynamics:** What happens if an external agent or policy alters an environmental rule (e.g., `move_up` now moves 2 cells instead of 1, or boundaries become periodic/toroidal)?
2. **Mechanism Shifts:** How do learned theories adapt when background rules shift between train and test environments?
3. **Theory Revision:** Can an agent that detects a prediction discrepancy $\hat{y} \ne y$ isolate which specific primitive in its theory failed, and revise that primitive's transition operator without retraining the full model?
4. **Counterfactual Validation:** Can a learned theory answer *"What would have happened if primitive $z_2$ had been applied instead of $z_1$ in an environment with an altered rule?"*

### D. What our proposed intervention experiment would add
1. An interventional benchmark where specific primitives are perturbed (e.g., modified step size, directional flip, or contextual gating).
2. Diagnostic evaluation of whether NEO's learned theories are causally modular (i.e. whether changing one primitive affects only that primitive's transitions while leaving others invariant).
3. A modular theory revision algorithm that localizes failure to a specific code and updates that codebook vector or transition parameter in an online, few-shot manner.

### E. Scientific Relevance
The foundational cognitive science literature on theory-theory (Carey, Gopnik, Wellman) defines a "theory" not merely as a compressed representation that reproduces observations, but as a **causal explanatory structure that supports counterfactual reasoning, resists spurious interventions, and undergoes systematic revision upon falsification**. Evaluating L2T under interventions and theory revision directly investigates these foundational criteria.

### F. Novelty & Scope Assessment
* Does the published L2T evaluate environmental/mechanistic interventions? **No.** L2T uses the term "intervention" solely in the context of overriding primitive selection during latent test-time search, and does not evaluate causal interventions on the environment dynamics.
* Does L2T perform post-failure theory revision? **No.** Once trained, NEO's theory representations are static and do not adapt upon prediction error.
* Literature Overlap: The proposed extension targets environmental/mechanistic intervention, mechanism-shift detection, and post-failure theory revision, which are **not identified in the currently audited literature** on unsupervised neurosymbolic theory induction.
* Conclusion: The scientific gap between observational induction (L2T) and interventional theory revision is well-demarcated and defensible.
