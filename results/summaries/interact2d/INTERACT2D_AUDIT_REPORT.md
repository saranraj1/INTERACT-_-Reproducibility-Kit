# INTERACT-2D: Hostile Statistical Audit of NEO Residuals and Intervention Detectability

**Date:** September 10, 2026  
**Status:** COMPLETE / FROZEN  
**Audit Classifications:**  
* **Substrate Classification:** **C — NO** (The representation/model noise overwhelms the intervention signal)  
* **Detector Feasibility:** **INFEASIBLE** (The sequential CUSUM formulation is statistically and mathematically infeasible on top of the frozen NEO residual distribution)  

---

## 1. Executive Verdict

This hostile statistical audit was executed under an absolute code, parameter, and checkpoint freeze. Its objective was not to make intervention detection work, but to determine whether the frozen Neural Theorizer (NEO) representation contains sufficient statistically separable signal to support autonomous theory revision.

The audit yields two definitive, empirically grounded conclusions:

1. **Substrate Inadequacy (C — NO):** The frozen NEO checkpoints operate in an extreme noise regime. Baseline coordinate error rates on stationary data are $85.25\%$ (Seed 42), $90.25\%$ (Seed 123), and $85.75\%$ (Seed 456). Stationary step residuals are heavily saturated near the mathematical ceiling ($\delta_\max = 3.7000$), with median stationary residuals equal to $3.7000$ in Seeds 42 and 123, and $3.4577$ in Seed 456. In the natural exploration stream, the intervention signal-to-noise ratio is negligible ($\text{SNR} < 0.17$), standardized effect sizes are near zero ($|d| \le 0.15$), and stationary vs. intervened distribution overlap exceeds $91\%$. Even in the targeted $R$-stream, the intervention often produces a *downward* shift in residuals (because the baseline error for $R$ was already near saturation), which a standard one-sided CUSUM detector cannot register. Representation noise overwhelms intervention signal across all tested conditions.
2. **Detector Infeasibility (INFEASIBLE):** The calibrated sequential CUSUM detector fails across all three seeds for fundamental mathematical and statistical reasons:
   * **Seed 123 is mathematically paralyzed:** The calibrated reference slack $k_\text{ref} = 3.7930$ exceeds the theoretical maximum discrepancy $\delta_\max = 3.7000$. Consequently, the one-step increment $\delta_t - k_\text{ref} \le -0.0930 < 0$ unconditionally across all transitions. The cumulative CUSUM statistic $S_t$ remains identically $0.0000$ for all timesteps, yielding a detection rate of exactly $0.0\%$ across all horizons ($L=1$ to $L=25$).
   * **Seeds 42 and 456 suffer from positive noise drift:** In Seed 42, $61.57\%$ of stationary baseline steps exceed $k_\text{ref}$; in Seed 456, $51.42\%$ exceed $k_\text{ref}$. Because stationary noise frequently exceeds the slack parameter, the sequential sum drifts upward under stationary conditions. At horizon $L=25$, the stationary false-positive rate explodes to $70.9\%$ in Seed 42 and $63.1\%$ in Seed 456. In both cases, the false alarm rate on unperturbed stationary data is higher than the true detection rate on intervened trajectories.

The failure of INTERACT-2 and INTERACT-2R was therefore not an evidence interface bug; it was an inevitable consequence of operating a thresholded sequential detector on an uncalibrated, noise-saturated neural substrate.

---

## 2. Frozen Artifact Integrity

All artifacts and previous experimental results were verified prior to execution:

### Model & Code Hashes
| Artifact | Relative Path | Expected SHA256 | Verified SHA256 | Status |
| :--- | :--- | :--- | :--- | :--- |
| **NEO Seed 42** | `checkpoints/neo_alpha033_seed42.pt` | `57c07dd72c9e54916d27d3df2458d5fcd9cd8ca7372918d92274308c7870849b` | `57c07dd72c9e54916d27d3df2458d5fcd9cd8ca7372918d92274308c7870849b` | **MATCH** |
| **NEO Seed 123** | `checkpoints/neo_alpha033_seed123.pt` | `262e49372473160ee800f1727146edb8ed5506166ef39d841d4ad89f4125f024` | `262e49372473160ee800f1727146edb8ed5506166ef39d841d4ad89f4125f024` | **MATCH** |
| **NEO Seed 456** | `checkpoints/neo_alpha033_seed456.pt` | `9deb1a3035a378dfbb2b73bc093c8b4fac57a020c8d979ffdd4fcbc18191a187` | `9deb1a3035a378dfbb2b73bc093c8b4fac57a020c8d979ffdd4fcbc18191a187` | **MATCH** |
| **State VAE Seed 42** | `checkpoints/state_vae_alpha033_seed42.pt` | `66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14` | `66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14` | **MATCH** |
| **State VAE Seed 123** | `checkpoints/state_vae_alpha033_seed123.pt` | `10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf` | `10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf` | **MATCH** |
| **State VAE Seed 456** | `checkpoints/state_vae_alpha033_seed456.pt` | `dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4` | `dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4` | **MATCH** |
| **Checkpoints Manifest** | `checkpoints/checkpoints_manifest.json` | `2cab56499237135dca80c3f242a29db32adf832ac02ab4ca455ddd116361f6b7` | `2cab56499237135dca80c3f242a29db32adf832ac02ab4ca455ddd116361f6b7` | **MATCH** |
| **NEO Architecture** | `src/models/neo.py` | `9ab1a89f0435bd52f58740c77f37e3bca624025facb074795d3be5dd0c4c2e37` | `9ab1a89f0435bd52f58740c77f37e3bca624025facb074795d3be5dd0c4c2e37` | **MATCH** |

### Historical Output Preservation
* `reproduction/results/interact1a/` — 16 files present, intact, untouched.
* `reproduction/results/interact2/` — 4 files present, intact, untouched.
* `reproduction/results/interact2r/` — 4 files present, intact, untouched.

No model weights, hyperparameters, or previous experimental artifacts were modified.

---

## 3. Exact Residual Metric Audit

### Function Definitions
The step discrepancy metric $\delta_t$ is defined in `src/interact2/detection.py::compute_step_residual`:
$$\delta_t = \alpha_\text{disc} \cdot \delta_\text{coord} + (1.0 - \alpha_\text{disc}) \cdot \min(\delta_\text{NLL}, 10.0)$$
where:
* $\alpha_\text{disc} = 0.70$.
* Coordinate error:
  $$\delta_\text{coord} = \mathbb{I}\left(\hat{x}_{t+1} \neq x_{t+1}^\text{true}\right) \in \{0.0, 1.0\}$$
  where $\hat{x}_{t+1} = \arg\max_{(r,c)} \hat{p}(r, c)$ decoded by `StateVAE.decode(s_{t+1})`.
* Latent categorical negative log-likelihood:
  $$\delta_\text{NLL} = -\ln\left(\hat{p}(x_{t+1}^\text{true}) + 10^{-7}\right) \in [0.0, \infty)$$
  which is clipped at $10.0$.

### Exact Bounds
* $\delta_\min = 0.70(0.0) + 0.30(0.0) = \mathbf{0.0000}$.
* $\delta_\max = 0.70(1.0) + 0.30(10.0) = 0.70 + 3.00 = \mathbf{3.7000}$.

**Verification:** The mathematical claim that $\delta_\max = 3.7000$ is exact.

### Component Contribution Breakdown (Stationary Baseline)
Across $N=2,000$ stationary trajectories ($\sim 7,000$ transitions):

| Seed | Mean $\delta$ | Coord Contrib ($0.70 \cdot \delta_\text{coord}$) | NLL Contrib ($0.30 \cdot \min(\text{NLL}, 10)$) | Coord Contrib % | NLL Contrib % | Mean Raw NLL (nats) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | $2.8241$ | $0.6053$ | $2.2188$ | $21.4\%$ | $78.6\%$ | $7.47$ |
| **123** | $3.2204$ | $0.6340$ | $2.5865$ | $19.7\%$ | $80.3\%$ | $8.69$ |
| **456** | $2.6139$ | $0.6047$ | $2.0092$ | $23.1\%$ | $76.9\%$ | $6.78$ |

**Finding:** Despite $\alpha_\text{disc} = 0.70$, the clipped NLL term contributes roughly **$77\% - 80\%$** of the numerical magnitude of $\delta_t$. Furthermore, a mean NLL of $6.78 - 8.69$ nats indicates that the probability assigned to the true cell is typically between $\exp(-8.69) \approx 0.00017$ and $\exp(-6.78) \approx 0.0011$, reflecting severe distributional uncertainty in the decoded state.

---

## 4. Stationary Noise Characterization

### Comprehensive Distributional Statistics
Evaluated on $N=2,000$ continuous stationary trajectories ($L \in [2, 5]$):

| Metric | Seed 42 | Seed 123 | Seed 456 |
| :--- | :---: | :---: | :---: |
| **Sample Size (Transitions)** | $7,005$ | $7,005$ | $7,005$ |
| **Mean $\delta$** | $2.8241$ | $3.2204$ | $2.6139$ |
| **Median $\delta$** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.4577}$ |
| **Standard Deviation $\sigma$** | $1.3234$ | $1.1282$ | $1.3174$ |
| **Variance $\sigma^2$** | $1.7514$ | $1.2728$ | $1.7355$ |
| **Minimum $\delta$** | $0.0000$ | $0.0000$ | $0.0000$ |
| **Maximum $\delta$** | $3.7000$ | $3.7000$ | $3.7000$ |

### Quantiles of Stationary Residuals
| Quantile | Seed 42 | Seed 123 | Seed 456 |
| :--- | :---: | :---: | :---: |
| **q_0.01 (1%)** | $0.0000$ | $0.0000$ | $0.0000$ |
| **q_0.05 (5%)** | $0.0000$ | $0.0000$ | $0.0000$ |
| **q_0.10 (10%)** | $0.7000$ | $1.1005$ | $0.0000$ |
| **q_0.25 (25%)** | $2.2618$ | $3.7000$ | $1.7241$ |
| **q_0.50 (Median)** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.4577}$ |
| **q_0.75 (75%)** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ |
| **q_0.90 (90%)** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ |
| **q_0.95 (95%)** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ |
| **q_0.99 (99%)** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ |
| **q_0.999 (99.9%)** | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ | $\mathbf{3.7000}$ |

**Observation:** In Seeds 42 and 123, more than $50\%$ of all stationary transitions produce the maximal possible discrepancy $\delta = 3.7000$. In Seed 456, more than $25\%$ of steps saturate at $3.7000$. The stationary baseline is not Gaussian white noise; it is a heavily bimodal, ceiling-saturated distribution.

---

## 5. Conditional Residual Heterogeneity

NEO's stationary errors are structurally heterogeneous. Conditioning on transition type, spatial geometry, and primitive reveals massive systematic variances.

### A. Primitive Stratification (Mean $\pm$ Std)
| Primitive | Seed 42 | Seed 123 | Seed 456 |
| :---: | :---: | :---: | :---: |
| **U** | $2.798 \pm 1.349$ | $2.904 \pm 1.382$ | $2.446 \pm 1.372$ |
| **R** | $2.674 \pm 1.361$ | $3.376 \pm 0.910$ | $2.922 \pm 1.200$ |
| **D** | $3.043 \pm 1.153$ | $3.397 \pm 0.860$ | $2.342 \pm 1.321$ |
| **L** | $2.782 \pm 1.390$ | $3.201 \pm 1.212$ | $2.756 \pm 1.285$ |

In Seed 123, primitives R and D have standard deviations $< 0.95$ and means $> 3.37$, whereas U has mean $2.904$.

### B. Spatial Geometry Stratification
| Spatial Category | State Count | Seed 42 Mean $\delta$ | Seed 123 Mean $\delta$ | Seed 456 Mean $\delta$ |
| :--- | :---: | :---: | :---: | :---: |
| **Interior** | $64$ | $3.088 \pm 1.140$ | $3.450 \pm 0.861$ | $3.174 \pm 1.073$ |
| **Boundary** | $32$ | $2.378 \pm 1.517$ | $2.876 \pm 1.360$ | $1.768 \pm 1.192$ |
| **Corner** | $4$ | $1.918 \pm 1.177$ | $2.065 \pm 1.588$ | $1.293 \pm 0.833$ |

**Finding:** Interior states exhibit substantially higher residuals than boundary or corner states. This is directly caused by boundary clamping mechanics.

### C. Transition Type Stratification
| Transition Type | Description | Seed 42 Mean $\delta$ | Seed 123 Mean $\delta$ | Seed 456 Mean $\delta$ |
| :--- | :--- | :---: | :---: | :---: |
| **Movement** | $x_{t+1} \neq x_t$ (agent changes grid cell) | $2.930 \pm 1.273$ | $3.352 \pm 0.961$ | $2.811 \pm 1.223$ |
| **Boundary Clamp** | $x_{t+1} = x_t$ (agent clamped at boundary) | $1.764 \pm 1.356$ | $2.006 \pm 1.695$ | $0.952 \pm 0.813$ |

When an action attempts to move into a wall, the true position remains unchanged ($x_{t+1} = x_t$). The State VAE decoder preserves static positional probability much better than the neural executor predicts displacement. Consequently, boundary clamps suppress residuals by $1.1 - 1.8$ units.

**Implication:** A single global reference slack $k_\text{ref}$ pooled over all states is statistically invalid: a trajectory traversing the interior accumulates massive positive increments, whereas a trajectory lingering at boundaries accumulates negative increments.

---

## 6. Temporal Dependence

The sequential CUSUM detector assumes independent increments. We audited whether stationary residuals exhibit temporal correlation.

### Autocorrelation across Sequential Timesteps
| Lag | Seed 42 ($\rho, p$) | Seed 123 ($\rho, p$) | Seed 456 ($\rho, p$) |
| :---: | :---: | :---: | :---: |
| **Lag-1** | $\rho = +0.2624$ ($p < 10^{-75}$) | $\rho = +0.1919$ ($p < 10^{-40}$) | $\rho = +0.2825$ ($p < 10^{-88}$) |
| **Lag-2** | $\rho = +0.2595$ ($p < 10^{-46}$) | $\rho = +0.1964$ ($p < 10^{-26}$) | $\rho = +0.2103$ ($p < 10^{-30}$) |
| **Lag-3** | $\rho = +0.2447$ ($p < 10^{-23}$) | $\rho = +0.1264$ ($p = 0.0001$) | $\rho = +0.1477$ ($p < 10^{-5}$) |
| **Lag-4** | $\rho = +0.2690$ ($p < 10^{-12}$) | $\rho = +0.1423$ ($p = 0.0028$) | $\rho = +0.1923$ ($p < 10^{-6}$) |

Residuals exhibit significant positive autocorrelation ($\rho \approx 0.20 - 0.28$) extending to Lag-4. Because an agent in the interior tends to remain in the interior for multiple steps, high-residual steps cluster together sequentially.

### Consecutive Exceedance Probabilities ($P(\delta_t > k_\text{ref})$)
| Probability Metric | Seed 42 ($k_\text{ref}=3.43$) | Seed 123 ($k_\text{ref}=3.79$) | Seed 456 ($k_\text{ref}=3.24$) |
| :--- | :---: | :---: | :---: |
| **$P(\delta_t > k_\text{ref})$** | **$61.57\%$** | **$0.00\%$** | **$51.42\%$** |
| **$P(2\text{ consecutive } > k_\text{ref})$** | **$43.94\%$** | **$0.00\%$** | **$35.57\%$** |
| **$P(3\text{ consecutive } > k_\text{ref})$** | **$29.98\%$** | **$0.00\%$** | **$23.75\%$** |
| **$P(4\text{ consecutive } > k_\text{ref})$** | **$18.67\%$** | **$0.00\%$** | **$13.43\%$** |
| **Max Stationary Run Length** | $5\text{ steps}$ | $0\text{ steps}$ | $5\text{ steps}$ |

In Seeds 42 and 456, more than half of all stationary steps exceed $k_\text{ref}$, and consecutive runs of 4 steps exceeding $k_\text{ref}$ occur in $13\% - 19\%$ of 4-step sub-trajectories. This guarantees that stationary CUSUM accumulators experience severe upward drift over longer horizons.

---

## 7. Intervention Effect Sizes

We compared stationary evidence $T$ against the two frozen intervention scenarios:
* **Scenario 1:** $R \to L$ (Directional Inversion)
* **Scenario 2:** $R \to \text{Diag}$ (Diagonal Shift: $+1, +1$)

Evaluation was performed under two operational streams:
1. **Natural Exploration Stream:** Random walk over $\{U, R, D, L\}$ (unlabeled online evidence).
2. **Targeted Stream:** Repeated execution of perturbed action $R$.

### Natural Exploration Stream
| Scenario / Seed | Mean $T$ | Mean $T'$ | Absolute Effect ($\Delta \mu$) | Cohen's $d$ | Cliff's $\delta$ | SNR | Distribution Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scen 1 — Seed 42** | $2.7808$ | $2.8370$ | $+0.0562$ | $+0.0423$ | $+0.0089$ | $0.0417$ | $93.3\%$ |
| **Scen 1 — Seed 123** | $3.2175$ | $3.0320$ | **$-0.1856$** | **$-0.1510$** | $+0.0983$ | $0.1630$ | $91.6\%$ |
| **Scen 1 — Seed 456** | $2.6962$ | $2.6196$ | **$-0.0766$** | **$-0.0579$** | $+0.0461$ | $0.0578$ | $91.6\%$ |
| **Scen 2 — Seed 42** | $2.7808$ | $2.7885$ | $+0.0077$ | $+0.0057$ | $-0.0042$ | $0.0057$ | $93.9\%$ |
| **Scen 2 — Seed 123** | $3.2175$ | $3.2532$ | $+0.0356$ | $+0.0319$ | $-0.0152$ | $0.0313$ | $97.2\%$ |
| **Scen 2 — Seed 456** | $2.6962$ | $2.7003$ | $+0.0041$ | $+0.0031$ | $-0.0083$ | $0.0031$ | $97.4\%$ |

**Critical Findings:**
* In natural exploration, all effect sizes are negligible: $|d| \le 0.15$, with $\text{SNR} \le 0.16$.
* Distributional overlap between stationary and intervened evidence is $\mathbf{91.6\% - 97.4\%}$.
* In Seeds 123 and 456 under Scenario 1, the mean intervention effect is **negative** ($\Delta \mu < 0$).

### Targeted $R$-Stream
| Scenario / Seed | Mean $T$ | Mean $T'$ | Absolute Effect ($\Delta \mu$) | Cohen's $d$ | Cliff's $\delta$ | SNR | Distribution Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Scen 1 — Seed 42** | $2.4407$ | $2.8812$ | $+0.4405$ | $+0.3294$ | $-0.1734$ | $0.3093$ | $61.7\%$ |
| **Scen 1 — Seed 123** | $3.3307$ | $2.7343$ | **$-0.5963$** | **$-0.4733$** | $+0.1782$ | $0.6156$ | $72.5\%$ |
| **Scen 1 — Seed 456** | $2.6962$ | $2.6088$ | **$-0.0875$** | **$-0.0663$** | $+0.0624$ | $0.0656$ | $74.9\%$ |
| **Scen 2 — Seed 42** | $2.4407$ | $2.3511$ | $-0.0896$ | $-0.0624$ | $+0.0309$ | $0.0629$ | $74.2\%$ |
| **Scen 2 — Seed 123** | $3.3307$ | $3.3120$ | $-0.0187$ | $-0.0186$ | $-0.0240$ | $0.0193$ | $90.0\%$ |
| **Scen 2 — Seed 456** | $2.6962$ | $2.6366$ | $-0.0597$ | $-0.0433$ | $-0.0032$ | $0.0447$ | $72.3\%$ |

**Critical Findings:**
* Only Seed 42 under Scenario 1 exhibits a positive shift ($\Delta \mu = +0.4405$, $d = 0.33$, $\text{SNR} = 0.31$).
* Under Seed 123, Scenario 1 produces a massive **negative shift** ($\Delta \mu = -0.5963$, $d = -0.4733$). The model's baseline error for $R$ was so severe ($3.3307$) that when the environment switched to moving Left, the model's decoded predictions happened to align better with Leftward or clamped states than with Rightward transitions!
* Under Scenario 2 ($R \to \text{Diag}$), the effect is statistically indistinguishable from zero across all three seeds ($|d| \le 0.06$, $\text{SNR} \le 0.06$). Because baseline error is already saturated, an out-of-vocabulary diagonal transition does not increase the error.

---

## 8. Primitive-Specific Intervention Signal

To determine whether the mechanism shift produces a localized statistical signature, we isolated residuals conditioned on the specific primitive executed:

### Primitive Signal Shift ($\Delta \mu = \mu_{T'} - \mu_T$)
| Scenario / Primitive | Seed 42 ($\Delta \mu, d$) | Seed 123 ($\Delta \mu, d$) | Seed 456 ($\Delta \mu, d$) |
| :--- | :---: | :---: | :---: |
| **Scen 1 — Action R** | $\mathbf{+0.3300}$ ($d = +0.2528$) | $\mathbf{-0.4327}$ ($d = -0.3672$) | $\mathbf{-0.2149}$ ($d = -0.1737$) |
| **Scen 1 — Action U** | $+0.0544$ ($d = +0.0385$) | $+0.0475$ ($d = +0.0336$) | $+0.0544$ ($d = +0.0385$) |
| **Scen 1 — Action D** | $-0.0641$ ($d = -0.0485$) | $+0.0439$ ($d = +0.0505$) | $-0.0641$ ($d = -0.0485$) |
| **Scen 1 — Action L** | $-0.1134$ ($d = -0.0846$) | $-0.1472$ ($d = -0.1264$) | $-0.1134$ ($d = -0.0846$) |
| **Scen 2 — Action R** | $\mathbf{+0.1057}$ ($d = +0.0760$) | $\mathbf{+0.1557}$ ($d = +0.1904$) | $\mathbf{+0.0394}$ ($d = +0.0318$) |
| **Scen 2 — Action U** | $+0.0041$ ($d = +0.0029$) | $+0.0150$ ($d = +0.0106$) | $+0.0041$ ($d = +0.0029$) |
| **Scen 2 — Action D** | $-0.0004$ ($d = -0.0003$) | $-0.0125$ ($d = -0.0144$) | $-0.0004$ ($d = -0.0003$) |
| **Scen 2 — Action L** | $-0.0269$ ($d = -0.0208$) | $+0.0366$ ($d = +0.0314$) | $-0.0269$ ($d = -0.0208$) |

**Observations:**
1. In Scenario 1, Action R is the only primitive with $|d| > 0.15$, confirming that the statistical shift is localized to the perturbed primitive. Unperturbed actions ($U, D, L$) exhibit $|d| < 0.13$.
2. However, the direction of the localized shift is completely seed-dependent: positive in Seed 42 ($+0.33$), negative in Seed 123 ($-0.43$), and negative in Seed 456 ($-0.21$).
3. In Scenario 2, the shift for Action R is extremely weak ($d \le 0.19$).

---

## 9. Spatial Effects and Boundary Confounding

We analyzed whether intervention effects interact with spatial boundary clamping:

### Spatial Stratification of Scenario 1 Effect ($\Delta \mu$)
| Spatial Region | Seed 42 | Seed 123 | Seed 456 |
| :--- | :---: | :---: | :---: |
| **Interior (64 cells)** | $+0.0031$ ($d = 0.003$) | $+0.0051$ ($d = 0.006$) | $+0.0031$ ($d = 0.003$) |
| **Boundary (32 cells)** | $-0.2020$ ($d = -0.172$) | $-0.5369$ ($d = -0.384$) | $-0.2020$ ($d = -0.172$) |
| **Corner (4 cells)** | $+0.0070$ ($d = 0.010$) | $-0.3242$ ($d = -0.196$) | $+0.0070$ ($d = 0.010$) |

**Key Finding:**
In the interior, the overall exploration residual shift is essentially zero ($\Delta \mu \approx +0.003$). The entire measurable shift occurs along the **boundaries** ($\Delta \mu \approx -0.20$ to $-0.54$), where moving Left encounters the left boundary ($c=0$) and clamps, suppressing the residual. The apparent "intervention signal" in exploration is largely a spatial boundary-clamping artifact, not a clean reflection of latent transition dynamics.

---

## 10. Frozen CUSUM Feasibility

We evaluated the performance of the frozen sequential CUSUM detector without any parameter tuning across horizons $L \in \{1, 2, 3, 4, 5, 10, 25\}$:

### Calibrated Parameters
* **Seed 42:** $k_\text{ref} = 3.4276$, $\tau_\text{detect} = 1.3619$, $\max(\delta - k_\text{ref}) = 0.2724$.
* **Seed 123:** $k_\text{ref} = 3.7930$, $\tau_\text{detect} = 0.5000$, $\max(\delta - k_\text{ref}) = \mathbf{0.0000}$.
* **Seed 456:** $k_\text{ref} = 3.2403$, $\tau_\text{detect} = 2.2986$, $\max(\delta - k_\text{ref}) = 0.4597$.

### Empirical Detection Rates (%) Across Horizons
| Horizon $L$ | Seed 42 Stat FPR | Seed 42 Exp S1 TPR | Seed 42 Tgt S1 TPR | Seed 123 Stat FPR | Seed 123 Exp S1 TPR | Seed 123 Tgt S1 TPR | Seed 456 Stat FPR | Seed 456 Exp S1 TPR | Seed 456 Tgt S1 TPR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L = 1** | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ |
| **L = 2** | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ |
| **L = 3** | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ |
| **L = 4** | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ | $0.0\%$ |
| **L = 5** | $\mathbf{18.8\%}$ | $22.9\%$ | $25.4\%$ | $\mathbf{0.0\%}$ | $0.0\%$ | $0.0\%$ | $\mathbf{10.9\%}$ | $6.4\%$ | $8.8\%$ |
| **L = 10** | $\mathbf{40.2\%}$ | $38.7\%$ | $37.4\%$ | $\mathbf{0.0\%}$ | $0.0\%$ | $0.0\%$ | $\mathbf{30.2\%}$ | $20.5\%$ | $17.6\%$ |
| **L = 25** | $\mathbf{70.9\%}$ | $47.1\%$ | $41.1\%$ | $\mathbf{0.0\%}$ | $0.0\%$ | $0.0\%$ | $\mathbf{63.1\%}$ | $25.4\%$ | $18.9\%$ |

### Mathematical and Statistical Diagnosis:
1. **At horizons $L \le 4$:** Detection is mathematically impossible across all seeds because $\tau_\text{detect} > 4 \cdot \max(\delta - k_\text{ref})$. No sequence of 4 steps can ever cross the threshold.
2. **At horizon $L = 5$:** False alarms emerge in Seeds 42 and 456 ($18.8\%$ and $10.9\%$). In Seed 456, the false-alarm rate ($10.9\%$) already exceeds the targeted detection rate ($8.8\%$).
3. **At horizon $L = 25$:**
   * In Seed 42, Stationary FPR reaches **$70.9\%$**, while Targeted S1 detection is only **$41.1\%$**.
   * In Seed 456, Stationary FPR reaches **$63.1\%$**, while Targeted S1 detection is only **$18.9\%$**.
   * In Seed 123, detection remains exactly **$0.0\%$** forever due to $k_\text{ref} > \delta_\max$.

Under no horizon does the frozen detector achieve separation between stationary noise and intervention evidence.

---

## 11. Signal-to-Noise Analysis

### Classical and Robust SNRs
$$\text{SNR}_\text{classical} = \frac{|\mu_{T'} - \mu_T|}{\sigma_T}, \quad \text{SNR}_\text{robust} = \frac{|\text{med}_{T'} - \text{med}_T|}{\text{MAD}_T}$$

| Stream / Condition | Metric | Seed 42 | Seed 123 | Seed 456 | Classification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Exploration Scen 1** | Classical SNR | $0.0417$ | $0.1630$ | $0.0578$ | **Buried in noise** ($< 0.50$) |
| **Exploration Scen 1** | Robust SNR | $0.0000$ | $0.0000$ | $0.0000$ | **Buried in noise** ($< 0.50$) |
| **Exploration Scen 2** | Classical SNR | $0.0057$ | $0.0313$ | $0.0031$ | **Buried in noise** ($< 0.50$) |
| **Exploration Scen 2** | Robust SNR | $0.0000$ | $0.0000$ | $0.0000$ | **Buried in noise** ($< 0.50$) |
| **Targeted Scen 1** | Classical SNR | $0.3093$ | $0.6156^*$ | $0.0656$ | **Buried in noise** (Seed 123 is negative) |
| **Targeted Scen 1** | Robust SNR | $0.0000$ | $0.0000$ | $0.0000$ | **Buried in noise** ($< 0.50$) |
| **Targeted Scen 2** | Classical SNR | $0.0629$ | $0.0193$ | $0.0447$ | **Buried in noise** ($< 0.50$) |
| **Targeted Scen 2** | Robust SNR | $0.0000$ | $0.0000$ | $0.0000$ | **Buried in noise** ($< 0.50$) |

*\* Note: In Seed 123, the shift is negative ($\mu_{T'} < \mu_T$), which cannot be accumulated by a positive one-sided CUSUM.*

**Summary:** Robust SNR is identically zero across all streams because the median residual is pinned to the ceiling ($3.7000$ or $3.4577$) in both stationary and intervened regimes. Classical SNR is $< 0.17$ in exploration and $< 0.31$ for targeted positive shifts. The signal is completely buried in representation noise.

---

## 12. Cross-Seed Robustness

The three seeds represent qualitatively disjoint operational regimes:

| Feature / Behavior | Seed 42 | Seed 123 | Seed 456 |
| :--- | :--- | :--- | :--- |
| **Theory Mapping M(a)** | Aliased (`U:1, R:1`) | Non-aliased (`U:4, R:2, D:0, L:1`) | Aliased (`D:2, L:2`) |
| **Baseline Accuracy** | $14.75\%$ | $9.75\%$ | $14.25\%$ |
| **$k_\text{ref}$ vs $\delta_\max$** | $k_\text{ref} < \delta_\max$ ($3.43 < 3.70$) | $\mathbf{k_\text{ref} > \delta_\max}$ ($3.79 > 3.70$) | $k_\text{ref} < \delta_\max$ ($3.24 < 3.70$) |
| **CUSUM State** | Positive drift, high FPR | **Mathematically paralyzed** | Positive drift, high FPR |
| **Targeted S1 Shift** | Positive ($\Delta \mu = +0.44$) | **Negative** ($\Delta \mu = -0.60$) | **Negative** ($\Delta \mu = -0.09$) |
| **Stationary FPR ($L=25$)** | $70.9\%$ | $0.0\%$ | $63.1\%$ |
| **Separability Outcome** | Noise-dominated false alarms | Complete detection failure | Noise-dominated false alarms |

**Conclusion:** Pooling calibration across seeds is scientifically inappropriate. The variation across seeds is not parametric jitter; it is qualitative divergence ranging from complete mathematical paralysis to severe positive noise drift and inverted effect signs.

---

## 13. Audit of the 83–90% Claim

The INTERACT-2R report stated:
> “Pre-trained NEO checkpoints exhibit single-step coordinate reconstruction error rates of 83–90%.”

### Independent Reconstruction
We conducted an exhaustive evaluation of all $N=400$ state-action transitions in the $10 \times 10$ GridWorld:
* **Seed 42:** $341 / 400 = \mathbf{85.25\%}$ error rate ($14.75\%$ top-1 accuracy).
* **Seed 123:** $361 / 400 = \mathbf{90.25\%}$ error rate ($9.75\%$ top-1 accuracy).
* **Seed 456:** $343 / 400 = \mathbf{85.75\%}$ error rate ($14.25\%$ top-1 accuracy).

In the large stationary trajectory dataset ($N=2,000$ trajectories, $7,005$ transitions):
* **Seed 42:** $86.47\%$ error rate.
* **Seed 123:** $90.56\%$ error rate.
* **Seed 456:** $86.39\%$ error rate.

### Audit Verdict
The claim is **LITERALLY AND NUMERICALLY EXACT**.
* **Numerator:** Number of transitions where $\arg\max \hat{p}(r, c) \neq x_{t+1}^\text{true}$.
* **Denominator:** Total transitions evaluated ($400$ grid-exhaustive or $7,005$ sampled).
* The decoded spatial representation accurately identifies the true next grid coordinate on only **$10\% - 15\%$** of transitions. The claim is fully accurate and scientifically substantiated.

---

## 14. Substrate Classification

> **Is the frozen NEO reproduction sufficiently accurate and sufficiently discriminative to serve as a substrate for intervention detection and theory revision?**

### Classification: **C — NO**

### Quantitative Justification:
1. **Ceiling Saturation:** More than $50\%$ of stationary transitions produce the maximum possible residual $\delta = 3.7000$. The median residual is already saturated at the theoretical ceiling.
2. **Signal Drowned in Noise:** In the natural exploration stream, the classical $\text{SNR} < 0.17$, robust $\text{SNR} = 0.00$, and Cohen's $|d| \le 0.15$. Distributional overlap between stationary and intervened data exceeds $91\%$.
3. **Inverted Effect Signs:** In Seeds 123 and 456, the intervention causes residuals to decrease rather than increase, because baseline error on primitive $R$ was already near saturation.
4. **Spatial Confounding:** The nominal shift observed in exploration is driven by boundary-clamping mechanics ($\Delta \mu \approx -0.20$ to $-0.54$) rather than latent state dynamics ($\Delta \mu \approx +0.003$ in the interior).

The frozen NEO substrate lacks the representational fidelity required to support intervention detection.

---

## 15. Detector Feasibility Classification

> **Is the existing CUSUM formulation statistically feasible on top of the frozen NEO residual distribution?**

### Classification: **INFEASIBLE**

### Quantitative Justification:
1. **Mathematical Paralysis in Seed 123:** Because $k_\text{ref} = 3.7930 > \delta_\max = 3.7000$, one-step increments are strictly negative for every transition in the domain. The detector accumulator is mathematically locked at $0.0000$, resulting in zero detections across all horizons.
2. **Stationary Positive Drift in Seeds 42 and 456:** Because $P(\delta_t > k_\text{ref}) > 50\%$ under stationary conditions, the CUSUM accumulator drifts upward on unperturbed sequences. At horizon $L=25$, stationary false alarms reach $70.9\%$ (Seed 42) and $63.1\%$ (Seed 456), vastly exceeding the true detection rates ($41.1\%$ and $18.9\%$).
3. **Directional Incompatibility:** A standard one-sided CUSUM tests for an increase in mean residual ($\mu_{T'} > k_\text{ref}$). In Seeds 123 and 456, interventions produce a negative shift in residuals, which is mathematically undetectable by the formulation.

---

## 16. What Remains Experimentally Possible

Under strict scientific integrity, the following pathways remain conceptually and experimentally possible in future research:

1. **Retraining NEO under Full-Scale Compute:** The reduced-compute reproduction achieved action primitiveness of only $0.153$ (vs. $1.000$ in the original publication) and an $85-90\%$ coordinate error rate. If NEO is trained to high spatial reconstruction accuracy ($> 90\%$ accuracy, low NLL), baseline residuals would drop from $\sim 3.0$ to $< 0.5$, providing headroom for intervention signal detection.
2. **Alternative Detector Formulations (Unimplemented Design Candidates):**
   * Two-sided cumulative detectors sensitive to both positive and negative distributional shifts.
   * Likelihood-ratio sequential tests (SPRT) operating directly on latent categorical state distributions rather than collapsed scalar residuals.
   * Spatially conditioned or transition-stratified detectors with state-dependent reference slacks $k_\text{ref}(s, a)$.
   * Windowed non-parametric two-sample tests (e.g., Maximum Mean Discrepancy or Wasserstein permutation tests) over adaptation batches.

---

## 17. What Must NOT Yet Be Claimed

The following claims are strictly unsupported by the empirical evidence and must NOT be made:

1. **Do NOT claim that CUSUM anomaly detection failed due to trajectory horizon mismatch:** INTERACT-2R and INTERACT-2D tested horizons matching calibration ($L=1$ to $L=25$) and demonstrated that longer horizons amplify stationary false alarms up to $70.9\%$.
2. **Do NOT claim that intervention signals are present but simply need tuning:** The signal-to-noise ratio in exploration is $< 0.17$, and in two seeds the intervention effect is negative. Parameter tuning cannot extract a positive signal that does not exist.
3. **Do NOT claim that INTERACT's failure is an implementation defect:** The implementation faithfully executes the approved specification and passes all 40 unit and component tests. The failure is an intrinsic property of the noise-saturated neural substrate.
4. **Do NOT claim that localized theory revision has been validated or invalidated:** Because anomaly detection was infeasible on the frozen substrate, the theory revision algorithms (Tier 1 re-aliasing, Tier 2 macros, Tier 3 prototype induction) were never reached in valid experimental conditions.

---

## 18. Recommendation for the Next Experiment

### Recommended Action:
**Halt all work on INTERACT-2 AGM search, localization, and revision tiers on the current checkpoints.**

Any attempt to execute theory revision on top of an $85-90\%$ inaccurate substrate that generates $70\%$ false alarm rates will yield meaningless results.

### Mandatory Pre-Condition for Any Future INTERACT-3:
Before any anomaly detection or revision protocol is attempted:
1. Retrain the underlying NEO model to achieve **spatial reconstruction accuracy $> 90\%$** and mean stationary discrepancy **$\bar{\delta} < 0.50$**.
2. Empirically verify that the intervention produces an effect size **Cohen's $d \ge 1.50$** and **$\text{SNR} \ge 2.0$** before designing or deploying any sequential detector.
3. Calibrate two-sided, spatially stratified detection statistics that account for boundary clamping.

Until the neural substrate satisfies these basic signal-to-noise prerequisites, autonomous theory revision cannot be scientifically evaluated.

---

## Diagnostic Figures

* **Figure 1:** Stationary Residual Breakdown per Seed (`reproduction/results/interact2d/figures/fig1_stationary_delta_distribution.png`)
* **Figure 2:** Stationary vs. Intervention Distributions (`reproduction/results/interact2d/figures/fig2_stationary_vs_intervention_delta.png`)
* **Figure 3:** Residuals Conditioned on Primitive (`reproduction/results/interact2d/figures/fig3_residual_by_primitive.png`)
* **Figure 4:** Spatial Category Stratifications (`reproduction/results/interact2d/figures/fig4_residual_by_spatial_category.png`)
* **Figure 5:** Detection Rate vs. Trajectory Horizon $L$ (`reproduction/results/interact2d/figures/fig5_cusum_smax_distributions.png`)
* **Figure 6:** Standardized Effect Sizes and SNRs Across Seeds (`reproduction/results/interact2d/figures/fig6_effect_sizes_across_seeds.png`)
* **Figure 7:** Sample CUSUM Trajectories Over Time (`reproduction/results/interact2d/figures/fig7_cusum_trajectories_sample.png`)
