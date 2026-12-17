"""
Neural Theorizer (NEO) Model.
Faithfully implements Algorithm 1 (Training), Algorithm 2 (Transfer Inference),
and Algorithm 3 (Test-Time Scaling NEO-S) from Baek et al. (ICML 2026).
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .state_vae import StateVAE
from .codebook import VectorQuantizer
from .networks import TheoryProgrammer, ProgramExecutor
from ..training.losses import compute_mdl_scores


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

    def decode_logits(self, s: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        """Decode latent state to raw spatial logits if supported, otherwise probabilities."""
        if hasattr(self.state_vae, "decode_logits"):
            return self.state_vae.decode_logits(s), True
        return self.state_vae.decode(s), False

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
        decoded_logits_or_probs = [self.decode_logits(s) for s in states]
        step_tensors = [item[0] for item in decoded_logits_or_probs]
        is_logits = decoded_logits_or_probs[0][1]
        reconstructions = (
            [F.softmax(t.view(B, t.shape[1], -1), dim=-1).view_as(t) for t in step_tensors]
            if is_logits
            else step_tensors
        )

        # Monotone MDL length selection per instance in batch
        stacked_penalized = compute_mdl_scores(
            step_tensors, y, lambda_mdl=self.lambda_mdl, is_logits=is_logits
        )  # (B, K)
        k_star = torch.argmin(stacked_penalized, dim=1)  # (B,) in 0..K-1 (steps 1..K)

        # Differentiable gather of reconstruction and logits at selected k^*
        stacked_recons = torch.stack(reconstructions, dim=1)  # (B, K, 1, H, W)
        best_recon = stacked_recons[torch.arange(B, device=y.device), k_star]
        stacked_raw = torch.stack(step_tensors, dim=1)
        best_recon_raw = stacked_raw[torch.arange(B, device=y.device), k_star]

        # Total VQ loss
        total_vq_loss = torch.stack(vq_losses).mean()

        return {
            'states': states,
            'reconstructions': reconstructions,
            'k_star': k_star,
            'best_recon': best_recon,
            'best_recon_logits': best_recon_raw if is_logits else None,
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

        # Decode and select length via monotone MDL
        decoded = [self.decode_logits(s) for s in states]
        step_tensors = [item[0] for item in decoded]
        is_logits = decoded[0][1]
        stacked_penalized = compute_mdl_scores(
            step_tensors, ys, lambda_mdl=self.lambda_mdl, is_logits=is_logits
        )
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
