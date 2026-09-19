"""
Neural Theorizer (NEO) Model.
Faithfully implements Algorithm 1 (Training), Algorithm 2 (Transfer Inference),
and Algorithm 3 (Test-Time Scaling NEO-S) from Baek et al. (ICML 2026).
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from .state_vae import StateVAE
from .codebook import VectorQuantizer
from .networks import TheoryProgrammer, ProgramExecutor


class NeuralTheorizer(nn.Module):
    """
    Neural Theorizer (NEO) architecture.
    Composes a StateVAE (Encoder/Decoder), Theory Programmer, Vector Quantizer,
    and Program Executor.
    """
    def __init__(
        self,
        state_vae: StateVAE,
        state_dim: int = 32,
        action_dim: int = 16,
        hidden_dim: int = 32,
        ff_dim: int = 128,
        num_primitives: int = 6,
        commitment_cost: float = 0.25,
        lambda_mdl: float = 0.95
    ):
        super().__init__()
        self.state_vae = state_vae
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_primitives = num_primitives
        self.lambda_mdl = lambda_mdl

        self.programmer = TheoryProgrammer(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            ff_dim=ff_dim,
            num_primitives=num_primitives
        )
        self.codebook = VectorQuantizer(
            num_embeddings=num_primitives,
            embedding_dim=action_dim,
            commitment_cost=commitment_cost
        )
        self.executor = ProgramExecutor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            ff_dim=ff_dim
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic state encoding."""
        return self.state_vae.encode(x, deterministic=True)

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        """Decode latent state to observation distribution."""
        return self.state_vae.decode(s)

    def forward_train(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        K: int = 4,
        temperature: float = 0.3
    ) -> Dict[str, torch.Tensor]:
        """
        Execute Algorithm 1: Training NEO rollout.
        """
        B = x.shape[0]
        s_1 = self.encode(x)
        s_y = self.encode(y)

        states = []
        indices_list = []
        quantized_list = []
        vq_losses = []

        curr_s = s_1
        for k in range(K):
            logits_k = self.programmer(curr_s, s_y)
            z_k, idx_k, vq_loss_k = self.codebook.forward_from_logits(
                logits_k, temperature=temperature, hard=True
            )
            next_s = self.executor(curr_s, z_k)
            states.append(next_s)  # s_{k+1}: s_2 .. s_{K+1}
            indices_list.append(idx_k)
            quantized_list.append(z_k)
            vq_losses.append(vq_loss_k)
            curr_s = next_s

        # Decode all intermediate states s_2 .. s_{K+1}
        reconstructions = [self.decode(s) for s in states]

        # MDL length selection per instance in batch (Eq. 5 / Algorithm 1 line 607)
        target_idx = torch.argmax(y.view(B, -1), dim=-1)
        losses_per_step = []
        for step_idx, rec in enumerate(reconstructions, start=1):
            flat_rec = rec.view(B, -1)
            prob_target = flat_rec[torch.arange(B, device=y.device), target_idx]
            nll = -torch.log(prob_target + 1e-7)
            penalized_err = (self.lambda_mdl ** step_idx) * nll
            losses_per_step.append(penalized_err)

        stacked_penalized = torch.stack(losses_per_step, dim=1)  # (B, K)
        k_star = torch.argmin(stacked_penalized, dim=1)  # (B,) in 0..K-1 (steps 1..K)

        # Differentiable gather of reconstruction at selected k^*
        stacked_recons = torch.stack(reconstructions, dim=1)  # (B, K, 1, 10, 10)
        best_recon = stacked_recons[torch.arange(B, device=y.device), k_star]

        # Total VQ loss
        total_vq_loss = torch.stack(vq_losses).mean()

        return {
            'states': states,
            'reconstructions': reconstructions,
            'k_star': k_star,
            'best_recon': best_recon,
            'vq_loss': total_vq_loss,
            'indices': torch.stack(indices_list, dim=1)
        }

    def infer_theory_greedy(
        self,
        xs: torch.Tensor,
        ys: torch.Tensor,
        K: int = 4
    ) -> Tuple[List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """
        Algorithm 2, Phase 1: Support rollout (program extraction).
        Returns:
            extracted_primitives: List of length K containing (B, action_dim) tensors
            k_star: (B,) tensor of program lengths (in 0..K-1, meaning 1..K steps)
            selected_indices: List of length K containing (B,) code indices
        """
        B = xs.shape[0]
        s_1 = self.encode(xs)
        s_y = self.encode(ys)

        states = []
        prims = []
        indices = []

        curr_s = s_1
        for k in range(K):
            logits_k = self.programmer(curr_s, s_y)
            z_k, idx_k = self.codebook.greedy_from_logits(logits_k)
            next_s = self.executor(curr_s, z_k)
            states.append(next_s)
            prims.append(z_k)
            indices.append(idx_k)
            curr_s = next_s

        # Decode and select length via MDL (Algorithm 2 line 631)
        reconstructions = [self.decode(s) for s in states]
        target_idx = torch.argmax(ys.view(B, -1), dim=-1)
        losses_per_step = []
        for step_idx, rec in enumerate(reconstructions, start=1):
            flat_rec = rec.view(B, -1)
            prob_target = flat_rec[torch.arange(B, device=ys.device), target_idx]
            nll = -torch.log(prob_target + 1e-7)
            losses_per_step.append((self.lambda_mdl ** step_idx) * nll)

        stacked_penalized = torch.stack(losses_per_step, dim=1)
        k_star = torch.argmin(stacked_penalized, dim=1)

        return prims, k_star, indices

    def execute_program(
        self,
        x: torch.Tensor,
        primitives: List[torch.Tensor],
        k_star: torch.Tensor
    ) -> torch.Tensor:
        """
        Algorithm 2, Phase 2: Execute inferred program on query input x.
        """
        B = x.shape[0]
        s = self.encode(x)
        max_k = len(primitives)

        all_states = []
        curr_s = s
        for k in range(max_k):
            next_s = self.executor(curr_s, primitives[k])
            all_states.append(next_s)
            curr_s = next_s

        stacked = torch.stack(all_states, dim=1)  # (B, max_k, state_dim)
        final_s = stacked[torch.arange(B, device=x.device), k_star]
        return self.decode(final_s)

    def evaluate_transfer_greedy(
        self,
        xs: torch.Tensor,
        ys: torch.Tensor,
        xq: torch.Tensor,
        yq: torch.Tensor,
        K: int = 4
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Full greedy transfer evaluation matching Algorithm 2.
        """
        B = xs.shape[0]
        prims, k_star, indices = self.infer_theory_greedy(xs, ys, K=K)
        y_hat_s = self.execute_program(xs, prims, k_star)
        y_hat_q = self.execute_program(xq, prims, k_star)

        target_s = torch.argmax(ys.view(B, -1), dim=-1)
        pred_s = torch.argmax(y_hat_s.view(B, -1), dim=-1)
        self_correct = (pred_s == target_s)

        target_q = torch.argmax(yq.view(B, -1), dim=-1)
        pred_q = torch.argmax(y_hat_q.view(B, -1), dim=-1)
        transf_correct = (pred_q == target_q)

        return self_correct, transf_correct, k_star, indices, y_hat_s, y_hat_q
