# Release Changelog

## [1.0.0] - 2026-09-19

### Initial Public Release
- **Core Implementation:** Pure PyTorch implementation of the NEO continuous-latent world model on OTIB-GridWorld environments, including StateVAE encoder, FiLM-MLP transition executor, discrete codebook induction, and MDL hypothesis selection.
- **Experimental Pipelines:**
  - Independent reproduction of NEO benchmark across Seeds 42, 123, 456.
  - Relative Displacement Grounding (RDG) and Relative Translation-Equivariant Grounding (RTEG) diagnostic controls.
  - Experiment E3 Two-Stage Decoupled Grounded Executor intervention and Stage 1 grounding gate verification.
  - Experiment E4 2x2 factorial intervention evaluating empirical sample-pool multiplicity ($N \in \{2,500, 10,000\}$) and optimizer exposure ($S \in \{1,000, 4,000\}$).
- **Checkpoints:** Frozen StateVAE ($d=32$, $\alpha=0.33$) and pre-trained NEO model checkpoints for Seeds 42, 123, and 456.
- **Publication Materials:** Complete LaTeX source, modular tables, vector figures, and cleanly compiled 12-page manuscript PDF.
- **Scientific Wording Calibration ($H_{\text{struct}}$):**
  - Section 2.2 and documentation updated to state: *"Spatial variation in the frozen StateVAE latent displacement geometry may constrain the FiLM-MLP executor's ability to extrapolate consistent spatial operations to unseen coordinates"* (calibrated from earlier phrasing that asserted an established structural barrier).
