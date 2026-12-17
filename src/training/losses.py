"""
Loss functions for NEO and baselines.
Implements Equation 6 (Total Loss), Equation 5 (MDL Length Selection),
and Section 3.4 (State Grounding Loss) from Baek et al. (ICML 2026).
"""

import math
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_grid_cross_entropy(
    pred: torch.Tensor,
    target_y: torch.Tensor,
    is_logits: bool = True,
    reduction: str = "mean"
) -> torch.Tensor:
    """
    Compute categorical negative log-likelihood on flattened 1xHxW grid predictions.
    Uses log-space F.cross_entropy when logits are supplied to prevent tail gradient underflow.
    """
    B = target_y.size(0)
    target_idx = torch.argmax(target_y.view(B, -1), dim=-1)
    flat_pred = pred.view(B, -1)
    if is_logits:
        return F.cross_entropy(flat_pred, target_idx, reduction=reduction)
    prob_target = flat_pred[torch.arange(B, device=target_y.device), target_idx]
    nll = -torch.log(prob_target.clamp_min(1e-12))
    return nll.mean() if reduction == "mean" else nll


def compute_mdl_scores(
    step_predictions: List[torch.Tensor],
    target_y: torch.Tensor,
    lambda_mdl: float = 0.95,
    is_logits: bool = True
) -> torch.Tensor:
    """
    Compute monotone Minimum Description Length scores across unrolled horizons k = 1..K:
        score(k) = NLL(k) + k * (-log(lambda_mdl))
    For 0 < lambda_mdl < 1, -log(lambda_mdl) > 0, so longer programs receive strictly larger
    penalties even when per-step NLL reaches 0 (equivalent to maximizing lambda_mdl^k * p(y | x, tau_k)).
    Returns tensor of shape (B, K).
    """
    if not (0.0 < lambda_mdl <= 1.0):
        raise ValueError(f"lambda_mdl must lie in (0, 1], got {lambda_mdl}")
    step_penalty = -math.log(lambda_mdl)
    losses_per_step = []
    for step_idx, pred in enumerate(step_predictions, start=1):
        nll = compute_grid_cross_entropy(pred, target_y, is_logits=is_logits, reduction="none")
        losses_per_step.append(nll + step_idx * step_penalty)
    return torch.stack(losses_per_step, dim=1)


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
    lambda_grounding: float = 0.1,
    is_logits: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes total training objective:
    L_NEO = lambda_rec * L_rec + lambda_vq * L_vq + lambda_grounding * L_state
    where L_rec = -log p_theta(y | x, tau) (Eq. 4).
    """
    rec_loss = compute_grid_cross_entropy(recon_y, target_y, is_logits=is_logits, reduction="mean")

    grounding_loss = compute_state_grounding_loss(states, state_vae)
    total_loss = lambda_rec * rec_loss + lambda_vq * vq_loss + lambda_grounding * grounding_loss

    return total_loss, rec_loss, vq_loss, grounding_loss

