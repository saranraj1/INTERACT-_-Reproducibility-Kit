# Diagnostic Control: Relative Displacement Grounding (RDG)

## Purpose
Relative Displacement Grounding (RDG) acts as a diagnostic control testing whether conditioning the transition function explicitly on relative coordinate displacements $\\Delta x, \\Delta y$ rather than absolute coordinate latents alters spatial generalization on the continuous StateVAE manifold.

## Diagnostic Finding
While relative coordinate parameterization guarantees coordinate translation by construction in pixel space, neural mapping through continuous latents without explicit equivariant constraints still exhibits metric distortion ($0.33\\text{--}0.41$ norm CV), demonstrating that displacement conditioning alone does not induce equivariant latent representations.
