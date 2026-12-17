"""Mathematical and gradient unit tests for NEO, VectorQuantizer, losses, and TTS."""

import unittest
import torch
import torch.nn as nn

from src.evaluation.tts import select_at_b_tts
from src.models.codebook import VectorQuantizer
from src.models.neo import NeuralTheorizer
from src.models.state_vae import StateVAE
from src.training.losses import compute_grid_cross_entropy, compute_mdl_scores


class TestModelsMath(unittest.TestCase):

    def test_vq_commitment_loss_nonzero_and_gradients(self):
        """F-02: forward_from_logits must emit non-zero VQ loss and non-zero gradients to logits & codebook."""
        torch.manual_seed(42)
        vq = VectorQuantizer(num_embeddings=6, embedding_dim=16, commitment_cost=0.25)
        logits = torch.randn(4, 6, requires_grad=True)

        quantized, indices, vq_loss = vq.forward_from_logits(logits, temperature=0.3, hard=True)
        self.assertEqual(quantized.shape, (4, 16))
        self.assertEqual(indices.shape, (4,))
        self.assertGreater(float(vq_loss.item()), 0.0)

        vq_loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNotNone(vq.embedding.weight.grad)
        self.assertGreater(float(torch.norm(logits.grad).item()), 1e-6)
        self.assertGreater(float(torch.norm(vq.embedding.weight.grad).item()), 1e-6)

    def test_mdl_score_monotone_length_preference(self):
        """F-01: Equal per-step NLL across k=1..5 must strictly select k=1 (step index 0)."""
        target = torch.zeros(2, 1, 10, 10)
        target[:, 0, 3, 4] = 1.0

        # Identical logits across 5 rollout steps -> shortest step must win argmin
        step_logits = []
        base = torch.zeros(2, 1, 10, 10)
        base[:, 0, 3, 4] = 10.0
        for _ in range(5):
            step_logits.append(base.clone())

        scores = compute_mdl_scores(step_logits, target, lambda_mdl=0.95, is_logits=True)
        self.assertEqual(scores.shape, (2, 5))
        for k_idx in range(4):
            self.assertTrue(torch.all(scores[:, k_idx] < scores[:, k_idx + 1]))
        k_star = torch.argmin(scores, dim=1)
        self.assertTrue(torch.equal(k_star, torch.zeros(2, dtype=torch.long)))

    def test_log_space_cross_entropy_no_tail_saturation(self):
        """F-07: Log-space cross-entropy preserves tail gradient even at 25.0 logit margin."""
        logits = torch.zeros(1, 1, 10, 10)
        logits[0, 0, 0, 0] = 25.0  # wrong peak logit -> prob_target ~ 1.4e-11
        logits.requires_grad_(True)

        target = torch.zeros(1, 1, 10, 10)
        target[0, 0, 9, 9] = 1.0

        loss = compute_grid_cross_entropy(logits, target, is_logits=True, reduction="mean")
        loss.backward()

        self.assertGreater(float(loss.item()), 20.0)
        self.assertGreater(float(torch.norm(logits.grad).item()), 0.5)

    def test_tts_selection_modes(self):
        """F-19: select_at_b_tts executes both majority_vote and min_nll selection modes cleanly."""
        torch.manual_seed(0)
        vae = StateVAE(state_dim=32, beta=1e-5)
        model = NeuralTheorizer(state_vae=vae, num_primitives=6)
        xs = torch.zeros(1, 1, 10, 10)
        xs[0, 0, 2, 2] = 1.0
        ys = torch.zeros(1, 1, 10, 10)
        ys[0, 0, 2, 3] = 1.0

        for mode in ("majority_vote", "min_nll"):
            s_ok, q_ok, prog = select_at_b_tts(model, xs, ys, xs, ys, B=8, K=4, selection_mode=mode)
            self.assertIsInstance(s_ok, bool)
            self.assertIsInstance(q_ok, bool)
            self.assertGreaterEqual(len(prog), 1)
            self.assertLessEqual(len(prog), 4)

        with self.assertRaises(ValueError):
            select_at_b_tts(model, xs, ys, xs, ys, B=4, K=2, selection_mode="invalid")

    def test_neo_forward_train_returns_logits_and_monotone_kstar(self):
        """F-01/F-07: forward_train returns logits for log-space loss and zero-padded constant steps select k*=0."""
        torch.manual_seed(7)
        vae = StateVAE(state_dim=32, beta=1e-5)
        neo = NeuralTheorizer(state_vae=vae)
        # Zero executor deltas -> all unroll steps stay at s_1 with equal NLL -> monotone MDL picks step 0
        for p in neo.executor.parameters():
            nn.init.zeros_(p)
        x = torch.zeros(4, 1, 10, 10)
        x[:, 0, 1, 1] = 1.0
        y = torch.zeros(4, 1, 10, 10)
        y[:, 0, 1, 2] = 1.0

        out = neo.forward_train(x, y, K=4, temperature=0.3)
        self.assertIsNotNone(out["best_recon_logits"])
        self.assertGreater(float(out["vq_loss"].item()), 0.0)
        self.assertTrue(torch.equal(out["k_star"], torch.zeros(4, dtype=torch.long)))


if __name__ == "__main__":
    unittest.main()
