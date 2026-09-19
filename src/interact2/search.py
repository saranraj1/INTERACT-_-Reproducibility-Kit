"""
AGM Hypothesis Search Module for INTERACT-2.
Implements the 3-Tier Hierarchical Hypothesis Search:
Tier 1: Discrete Re-Aliasing (0 continuous params)
Tier 2: Length-2 Composition Search (0 continuous params)
Tier 3: Constrained Continuous Prototype Induction (16 continuous params)
"""

from typing import List, Dict, Tuple, Optional, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.data.gridworld import pos_to_tensor, tensor_to_pos
from .theory import Theory


class AGMHypothesisSearch:
    """
    Hierarchical Hypothesis Search executing discrete-first epistemic revision.
    """

    def __init__(
        self,
        theory: Theory,
        adapt_tolerance: float = 0.05,
        tier3_max_steps: int = 150,
        tier3_lr: float = 0.01,
        lambda_reg: float = 0.01,
        beta_sim: float = 0.10
    ):
        self.theory = theory
        self.epsilon_adapt_tol = adapt_tolerance
        self.tier3_max_steps = tier3_max_steps
        self.tier3_lr = tier3_lr
        self.lambda_reg = lambda_reg
        self.beta_sim = beta_sim

    def execute_search(
        self,
        culprit_primitive: str,
        adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    ) -> Dict[str, Any]:
        """
        Execute the AGM hierarchical search cascade on adaptation observations.
        adaptation_data is a list of ((r, c), (r_next, c_next)) for the culprit primitive.
        """
        if len(adaptation_data) == 0:
            return {
                'success': False,
                'tier': None,
                'candidate_theory': None,
                'failure_reason': 'NO_ADAPTATION_DATA'
            }

        # -------------------------------------------------------------
        # TIER 1: DISCRETE RE-ALIASING
        # -------------------------------------------------------------
        t1_result = self.search_tier1(culprit_primitive, adaptation_data)
        if t1_result['success']:
            return t1_result

        # -------------------------------------------------------------
        # TIER 2: LENGTH-2 COMPOSITION SEARCH
        # -------------------------------------------------------------
        t2_result = self.search_tier2(culprit_primitive, adaptation_data)
        if t2_result['success']:
            return t2_result

        # -------------------------------------------------------------
        # TIER 3: CONSTRAINED PROTOTYPE INDUCTION
        # -------------------------------------------------------------
        t3_result = self.search_tier3(culprit_primitive, adaptation_data)
        return t3_result

    def search_tier1(
        self,
        culprit: str,
        adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    ) -> Dict[str, Any]:
        """
        Tier 1: Enumerate all K_p=6 existing codebook tokens.
        """
        k_orig = self.theory.mapping[culprit]
        z_orig = self.theory.get_embedding(k_orig)
        num_prims = self.theory.model.num_primitives

        candidates = []
        for k in range(num_prims):
            # Compute discrete adaptation error
            errors = 0
            for start_pos, target_pos in adaptation_data:
                x_tensor = pos_to_tensor(start_pos[0], start_pos[1]).unsqueeze(0).to(self.theory.device)
                s = self.theory.encode(x_tensor)
                z_k = self.theory.get_embedding(k)
                s_next = self.theory.model.executor(s, z_k)
                y_hat = self.theory.decode(s_next)
                pred_pos = tensor_to_pos(y_hat.squeeze(0))
                if pred_pos != target_pos:
                    errors += 1

            loss_adapt = errors / len(adaptation_data)
            if loss_adapt <= self.epsilon_adapt_tol:
                z_k = self.theory.get_embedding(k)
                dist = float(torch.norm(z_k - z_orig).item())
                candidates.append((k, loss_adapt, dist))

        if len(candidates) > 0:
            # Deterministic tie-breaking: argmin [loss + 0.001 * dist], breaking ties by index
            candidates.sort(key=lambda item: (item[1] + 0.001 * item[2], item[0]))
            best_k, best_loss, best_dist = candidates[0]

            candidate_theory = self.theory.clone()
            candidate_theory.apply_tier1_realiasing(culprit, best_k)

            return {
                'success': True,
                'tier': 1,
                'tier_name': 'TIER_1_REALIASING',
                'selected_code': best_k,
                'adapt_loss': best_loss,
                'param_cost': 0,
                'candidate_theory': candidate_theory,
                'num_candidates_accepted': len(candidates)
            }

        return {
            'success': False,
            'tier': 1,
            'tier_name': 'TIER_1_REALIASING',
            'failure_reason': 'ERR_T1_REJECT'
        }

    def search_tier2(
        self,
        culprit: str,
        adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    ) -> Dict[str, Any]:
        """
        Tier 2: Enumerate all K_p^2 = 36 length-2 macro compositions.
        """
        num_prims = self.theory.model.num_primitives
        candidates = []

        for k1 in range(num_prims):
            for k2 in range(num_prims):
                errors = 0
                for start_pos, target_pos in adaptation_data:
                    x_tensor = pos_to_tensor(start_pos[0], start_pos[1]).unsqueeze(0).to(self.theory.device)
                    s = self.theory.encode(x_tensor)
                    s_next = self.theory.forward_macro(s, k1, k2)
                    y_hat = self.theory.decode(s_next)
                    pred_pos = tensor_to_pos(y_hat.squeeze(0))
                    if pred_pos != target_pos:
                        errors += 1

                loss_macro = errors / len(adaptation_data)
                if loss_macro <= self.epsilon_adapt_tol:
                    # Tie-breaking priority: loss, then deterministic index ordering
                    tie_score = float(loss_macro + 0.0001 * (k1 * num_prims + k2))
                    candidates.append((k1, k2, loss_macro, tie_score))

        if len(candidates) > 0:
            candidates.sort(key=lambda item: (item[3], item[0], item[1]))
            best_k1, best_k2, best_loss, _ = candidates[0]

            candidate_theory = self.theory.clone()
            candidate_theory.apply_tier2_macro(culprit, best_k1, best_k2)

            return {
                'success': True,
                'tier': 2,
                'tier_name': 'TIER_2_COMPOSITION',
                'macro_pair': (best_k1, best_k2),
                'adapt_loss': best_loss,
                'param_cost': 0,
                'candidate_theory': candidate_theory,
                'num_candidates_accepted': len(candidates)
            }

        return {
            'success': False,
            'tier': 2,
            'tier_name': 'TIER_2_COMPOSITION',
            'failure_reason': 'ERR_T2_REJECT'
        }

    def search_tier3(
        self,
        culprit: str,
        adaptation_data: List[Tuple[Tuple[int, int], Tuple[int, int]]]
    ) -> Dict[str, Any]:
        """
        Tier 3: Surgically induce a single 16-dimensional continuous prototype.
        Strictly freezes all neural weights theta, VAE psi, and untouched codebook tokens.
        """
        target_code_idx = self.theory.mapping[culprit]
        z_init = self.theory.get_embedding(target_code_idx).detach().clone().view(1, -1)

        # Compute codebook statistics for manifold regularizer
        all_embeddings = []
        for k in range(self.theory.model.num_primitives):
            all_embeddings.append(self.theory.get_embedding(k).detach().view(-1))
        emb_tensor = torch.stack(all_embeddings)  # (K_p, 16)
        r_max = float(torch.norm(emb_tensor, dim=-1).max().item())

        # Compute max pairwise cosine similarity between existing codes
        normed = F.normalize(emb_tensor, p=2, dim=-1)
        sim_matrix = torch.matmul(normed, normed.t())
        sim_matrix.fill_diagonal_(-1.0)
        rho_max = float(sim_matrix.max().item())

        # Encode adaptation states
        latent_pairs = []
        for start_pos, target_pos in adaptation_data:
            x_start = pos_to_tensor(start_pos[0], start_pos[1]).unsqueeze(0).to(self.theory.device)
            x_target = pos_to_tensor(target_pos[0], target_pos[1]).unsqueeze(0).to(self.theory.device)
            s_start = self.theory.encode(x_start)
            s_target = self.theory.encode(x_target)
            latent_pairs.append((s_start, s_target, target_pos))

        # Single 16-d trainable parameter (1, 16)
        z_param = nn.Parameter(z_init.clone())
        optimizer = torch.optim.Adam([z_param], lr=self.tier3_lr, betas=(0.9, 0.999), eps=1e-8)

        # Optimization loop
        steps_run = 0
        converged = False

        for step in range(self.tier3_max_steps):
            optimizer.zero_grad()
            mse_losses = []

            for s_start, s_target, _ in latent_pairs:
                s_pred = self.theory.model.executor(s_start, z_param)
                mse_losses.append(F.mse_loss(s_pred, s_target))

            loss_mse = torch.stack(mse_losses).mean()

            # Manifold regularizer: sphere bound + cosine repulsion from other codes
            norm_excess = F.relu(torch.norm(z_param) - r_max) ** 2
            sim_penalty = torch.tensor(0.0, device=self.theory.device)
            z_normed = F.normalize(z_param.view(-1), p=2, dim=-1)
            for k in range(self.theory.model.num_primitives):
                if k != target_code_idx:
                    other_normed = F.normalize(all_embeddings[k], p=2, dim=-1)
                    cos_sim = torch.sum(z_normed * other_normed)
                    sim_penalty = sim_penalty + (F.relu(cos_sim - rho_max) ** 2)

            total_loss = loss_mse + self.lambda_reg * norm_excess + self.beta_sim * sim_penalty
            total_loss.backward()
            optimizer.step()
            steps_run += 1

            # Check discrete accuracy
            with torch.no_grad():
                discrete_errors = 0
                for s_start, _, true_pos in latent_pairs:
                    s_pred = self.theory.model.executor(s_start, z_param)
                    y_hat = self.theory.decode(s_pred)
                    pred_pos = tensor_to_pos(y_hat.squeeze(0))
                    if pred_pos != true_pos:
                        discrete_errors += 1
                if discrete_errors == 0:
                    converged = True
                    break

        final_errors = 0
        with torch.no_grad():
            for s_start, _, true_pos in latent_pairs:
                s_pred = self.theory.model.executor(s_start, z_param)
                y_hat = self.theory.decode(s_pred)
                pred_pos = tensor_to_pos(y_hat.squeeze(0))
                if pred_pos != true_pos:
                    final_errors += 1
        final_loss = final_errors / len(adaptation_data)

        # Rollback check
        if final_loss <= self.epsilon_adapt_tol:
            candidate_theory = self.theory.clone()
            candidate_theory.apply_tier3_prototype(culprit, z_param.detach())
            return {
                'success': True,
                'tier': 3,
                'tier_name': 'TIER_3_PROTOTYPE',
                'adapt_loss': final_loss,
                'param_cost': 16,
                'steps_run': steps_run,
                'converged': converged,
                'candidate_theory': candidate_theory
            }

        return {
            'success': False,
            'tier': 3,
            'tier_name': 'TIER_3_PROTOTYPE',
            'failure_reason': 'ERR_T3_DIVERGE',
            'final_loss': final_loss,
            'steps_run': steps_run
        }
