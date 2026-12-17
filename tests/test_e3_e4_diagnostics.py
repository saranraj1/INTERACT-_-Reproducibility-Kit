"""Unit tests for E4 geometric diagnostics (interior vs boundary norm_cv) and codebook counting."""

import unittest
import torch
import torch.nn as nn

from experiments.e4_factorial_multiplicity.run_e4_pipeline import (
    compute_latent_geometry_descriptors,
    get_spatial_partition,
)
from src.models.codebook import VectorQuantizer


class _LinearCoordEncoder(nn.Module):
    def forward(self, x):
        b = x.shape[0]
        s = torch.zeros(b, 32)
        for i in range(b):
            nz = (x[i, 0] > 0.5).nonzero(as_tuple=False)
            if len(nz) > 0:
                s[i, 0] = nz[0, 0].float()
                s[i, 1] = nz[0, 1].float()
        return s, s, torch.zeros_like(s)


class _SmoothCoordVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _LinearCoordEncoder()

    def encode(self, x, deterministic=True):
        z, _, _ = self.encoder(x)
        return z


class TestE3E4Diagnostics(unittest.TestCase):

    def test_norm_cv_excludes_clamped_boundary_self_loops(self):
        """F-11: Clamped boundary self-loops must not inflate cardinal norm_cv on validation edge cells."""
        vae = _SmoothCoordVAE()
        _, val_cells = get_spatial_partition()
        descs = compute_latent_geometry_descriptors(vae, val_cells, device="cpu")

        # (0, 0) is a corner validation cell with 2 clamped self-loops (U, L) and 2 valid unit moves (D, R)
        self.assertAlmostEqual(descs[(0, 0)]["norm_cv"], 0.0, places=6)
        self.assertGreater(descs[(0, 0)]["full_norm_cv_with_self_loops"], 0.5)
        self.assertAlmostEqual(descs[(0, 0)]["disp_norm"], 1.0, places=6)

    def test_codebook_empirical_distinct_token_counting(self):
        """F-21: Collapsed codebook (all equal vectors) has 1 distinct token vs 6 when distinct."""
        cb = VectorQuantizer(num_embeddings=6, embedding_dim=16)
        with torch.no_grad():
            cb.embedding.weight.zero_()
            distinct_collapsed = []
            for i in range(cb.embedding.weight.shape[0]):
                v = cb.embedding.weight[i]
                if all(torch.norm(v - rep).item() > 1e-3 for rep in distinct_collapsed):
                    distinct_collapsed.append(v)
        self.assertEqual(len(distinct_collapsed), 1)

        with torch.no_grad():
            for i in range(6):
                cb.embedding.weight[i, 0] = float(i)
            distinct_active = []
            for i in range(cb.embedding.weight.shape[0]):
                v = cb.embedding.weight[i]
                if all(torch.norm(v - rep).item() > 1e-3 for rep in distinct_active):
                    distinct_active.append(v)
        self.assertEqual(len(distinct_active), 6)


if __name__ == "__main__":
    unittest.main()
