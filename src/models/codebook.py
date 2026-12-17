"""
Vector Quantization & Primitive Codebook module for NEO.
Implements Gumbel-Softmax relaxation, discrete code selection, and VQ commitment losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class VectorQuantizer(nn.Module):
    """
    Codebook of discrete primitive actions E = {e_1, ..., e_M'} in R^action_dim.
    Supports Gumbel-Softmax training and greedy/temperature sampling at inference.
    """
    def __init__(
        self,
        num_embeddings: int = 6,
        embedding_dim: int = 16,
        commitment_cost: float = 0.25
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        # Initialize codebook embeddings with small random uniform values
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward_from_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 0.3,
        hard: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Differentiable selection using Gumbel-Softmax over codebook entries.
        Args:
            logits: (B, num_embeddings)
            temperature: Gumbel-Softmax temperature tau
            hard: If True, uses straight-through discrete one-hot during forward pass
        Returns:
            quantized: (B, embedding_dim)
            indices: (B,)
            vq_loss: scalar commitment loss
        """
        probs = F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)
        indices = torch.argmax(probs, dim=-1)

        # Hard/STE quantized vector via straight-through matrix multiplication
        quantized = torch.matmul(probs, self.embedding.weight)

        # Continuous soft codebook expectation regularizes both codebook rows and logit sharpness
        probs_soft = F.softmax(logits / max(1e-4, temperature), dim=-1)
        z_soft = torch.matmul(probs_soft, self.embedding.weight)
        loss_codebook = F.mse_loss(quantized, z_soft.detach())
        loss_commit = F.mse_loss(z_soft, quantized.detach())
        vq_loss = loss_codebook + self.commitment_cost * loss_commit

        return quantized, indices, vq_loss

    def forward_from_continuous(
        self,
        z_continuous: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Standard VQ nearest-neighbor quantization for continuous embeddings.
        Args:
            z_continuous: (B, embedding_dim)
        Returns:
            quantized: (B, embedding_dim)
            indices: (B,)
            vq_loss: scalar
        """
        # Distances from z_continuous to codebook vectors: (B, num_embeddings)
        distances = (
            torch.sum(z_continuous ** 2, dim=-1, keepdim=True)
            + torch.sum(self.embedding.weight ** 2, dim=-1)
            - 2 * torch.matmul(z_continuous, self.embedding.weight.t())
        )
        indices = torch.argmin(distances, dim=-1)
        quantized = self.embedding(indices)

        # Straight-through gradient estimator
        loss = F.mse_loss(quantized.detach(), z_continuous) + self.commitment_cost * F.mse_loss(quantized, z_continuous.detach())
        quantized = z_continuous + (quantized - z_continuous).detach()

        return quantized, indices, loss

    def get_embedding(self, indices: torch.Tensor) -> torch.Tensor:
        """Retrieve code vectors by index."""
        return self.embedding(indices)

    def sample_from_logits(self, logits: torch.Tensor, temperature: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """Test-time sampling with temperature scaling."""
        scaled_logits = logits / max(1e-4, temperature)
        probs = F.softmax(scaled_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        indices = dist.sample()
        quantized = self.embedding(indices)
        return quantized, indices

    def greedy_from_logits(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Test-time deterministic argmax selection."""
        indices = torch.argmax(logits, dim=-1)
        quantized = self.embedding(indices)
        return quantized, indices
