"""
Baselines Module for INTERACT-2.
Implements standard adaptation baselines:
B0: Frozen NEO (Lower Bound)
B1: Full Model Fine-Tuning (Catastrophic Forgetting Benchmark)
B2: Naive Token PEFT (Unregularized Embedding Tuning without Verification)
B3: Random-Token Mutation (Specificity Control)
"""

from typing import List, Tuple, Optional
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from src.data.gridworld import pos_to_tensor
from .theory import Theory


def run_baseline_b0_frozen(theory: Theory) -> Theory:
    """B0: Frozen NEO. Returns identical theory with zero adaptation."""
    return theory.clone()


def run_baseline_b1_full_finetuning(
    theory: Theory,
    adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    action: str,
    steps: int = 50,
    lr: float = 1e-4
) -> Theory:
    """
    B1: Fine-Tuning Baseline.
    Unfreezes executor theta and codebook E (leaving VAE psi and programmer frozen)
    and trains on adaptation observations.
    Demonstrates catastrophic interference on untouched operators.
    """
    # Clone underlying model by creating a fresh copy of state_dict
    cloned_theory = theory.clone()
    # Enable gradients on executor and codebook for this baseline
    model_copy = copy.deepcopy(theory.model)
    model_copy.train()

    trainable_params = list(model_copy.executor.parameters()) + list(model_copy.codebook.parameters())
    for p in trainable_params:
        p.requires_grad = True

    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    code_idx = cloned_theory.mapping[action]

    for step in range(steps):
        optimizer.zero_grad()
        losses = []
        for start_pos, target_pos in adaptation_data:
            x_start = pos_to_tensor(start_pos[0], start_pos[1]).unsqueeze(0).to(theory.device)
            x_target = pos_to_tensor(target_pos[0], target_pos[1]).unsqueeze(0).to(theory.device)
            s_start = model_copy.encode(x_start)
            s_target = model_copy.encode(x_target)

            idx_tensor = torch.tensor([code_idx], device=theory.device)
            z = model_copy.codebook.get_embedding(idx_tensor)
            s_pred = model_copy.executor(s_start, z)
            losses.append(F.mse_loss(s_pred, s_target))

        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()

    model_copy.eval()
    for p in model_copy.parameters():
        p.requires_grad = False

    cloned_theory.model = model_copy
    return cloned_theory


def run_baseline_b2_naive_peft(
    theory: Theory,
    adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]],
    action: str,
    steps: int = 50,
    lr: float = 0.01
) -> Theory:
    """
    B2: Naive Token PEFT.
    Direct gradient descent on z_a without anomaly detection, fault localization,
    manifold regularization, or verification gates.
    """
    cloned_theory = theory.clone()
    target_idx = cloned_theory.mapping[action]
    z_init = cloned_theory.get_embedding(target_idx).detach().clone()

    z_param = nn.Parameter(z_init)
    optimizer = torch.optim.Adam([z_param], lr=lr)

    for step in range(steps):
        optimizer.zero_grad()
        losses = []
        for start_pos, target_pos in adaptation_data:
            x_start = pos_to_tensor(start_pos[0], start_pos[1]).unsqueeze(0).to(theory.device)
            x_target = pos_to_tensor(target_pos[0], target_pos[1]).unsqueeze(0).to(theory.device)
            s_start = cloned_theory.encode(x_start)
            s_target = cloned_theory.encode(x_target)

            s_pred = cloned_theory.model.executor(s_start, z_param)
            losses.append(F.mse_loss(s_pred, s_target))

        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()

    cloned_theory.apply_tier3_prototype(action, z_param.detach())
    return cloned_theory


def run_baseline_b3_random_mutation(
    theory: Theory,
    untouched_actions: Optional[List[str]] = None,
    seed: int = 42
) -> Theory:
    """
    B3: Random-Token Mutation.
    Arbitrarily modifies a random untouched primitive to prove specificity.
    """
    if untouched_actions is None:
        untouched_actions = ['U', 'D', 'L']

    rng = random.Random(seed)
    chosen_act = rng.choice(untouched_actions)

    cloned_theory = theory.clone()
    target_idx = cloned_theory.mapping[chosen_act]
    z_orig = cloned_theory.get_embedding(target_idx)
    # Seeded deterministic Gaussian perturbation
    gen = torch.Generator(device=z_orig.device).manual_seed(seed)
    noise = torch.randn(z_orig.shape, generator=gen, device=z_orig.device, dtype=z_orig.dtype)
    z_mutated = z_orig + 0.5 * noise
    cloned_theory.apply_tier3_prototype(chosen_act, z_mutated)
    return cloned_theory
