"""
Loss functions for NEO and baselines.
Implements Equation 6 (Total Loss), Equation 5 (MDL Length Selection),
and Section 3.4 (State Grounding Loss) from Baek et al. (ICML 2026).
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_state_grounding_loss(
    states: List[torch.Tensor],
    state_vae: nn.Module
) -> torch.Tensor:
    """
    Equation 7: L_state = sum_{k=1}^K || s_k - sg[E(D(s_k))] ||^2.
    Anchors intermediate states to the valid observation manifold.
    """
    grounding_losses = []
    # Ground all intermediate states s_1 ... s_K
    for s_k in states:
        with torch.no_grad():
            x_rec = state_vae.decode(s_k)
            s_grounded = state_vae.encode(x_rec, deterministic=True)
        # Update only transition/state parameters, stop gradient on target
        loss_k = F.mse_loss(s_k, s_grounded.detach())
        grounding_losses.append(loss_k)

    return torch.stack(grounding_losses).sum()


def compute_neo_total_loss(
    recon_y: torch.Tensor,
    target_y: torch.Tensor,
    vq_loss: torch.Tensor,
    states: List[torch.Tensor],
    state_vae: nn.Module,
    lambda_rec: float = 1.0,
    lambda_vq: float = 1.0,
    lambda_grounding: float = 0.1
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes total training objective:
    L_NEO = lambda_rec * L_rec + lambda_vq * L_vq + lambda_grounding * L_state
    where L_rec = -log p_theta(y | x, tau) (Eq. 4).
    """
    B = target_y.size(0)
    target_idx = torch.argmax(target_y.view(B, -1), dim=-1)
    rec_flat = recon_y.view(B, -1)
    prob_target = rec_flat[torch.arange(B, device=target_y.device), target_idx]
    rec_loss = torch.mean(-torch.log(prob_target + 1e-7))

    grounding_loss = compute_state_grounding_loss(states, state_vae)
    total_loss = lambda_rec * rec_loss + lambda_vq * vq_loss + lambda_grounding * grounding_loss

    return total_loss, rec_loss, vq_loss, grounding_loss

