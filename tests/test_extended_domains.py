"""
Tests for extended domains beyond 10x10 GridWorld:
  - OTIB-Arithmetic (100-bin blurred perceptual line, contiguous [40..59] holdout)
  - 16x16 Continuous Gaussian-Blob Arena (contiguous 6x6 quadrant holdout + sub-pixel jitter)
  - ArithmeticStateVAE & ArenaStateVAE compatibility with unmodified NeuralTheorizer
"""

import random

import torch

from src.data.arithmetic import (
    ARITH_SPLIT_PROGRAMS,
    ArithmeticOTIBDataset,
    get_arithmetic_partition,
    state_to_perceptual_tensor,
)
from src.data.continuous_arena import (
    ARENA_SIZE,
    SPLIT_PROGRAMS,
    ContinuousArenaDataset,
    blob_to_tensor,
    get_arena_quadrant_partition,
)
from src.models.domain_vaes import ArenaStateVAE, ArithmeticStateVAE, EquivLinearArithmeticVAE
from src.models.neo import NeuralTheorizer


class TestExtendedDomains:
    def test_arithmetic_partition_and_determinism(self):
        train_s, val_s = get_arithmetic_partition()
        assert len(train_s) == 80
        assert len(val_s) == 20
        assert val_s == list(range(40, 60))
        assert set(train_s).isdisjoint(set(val_s))

        # Perceptual gaussian density property (not one-hot delta)
        p = state_to_perceptual_tensor(45, jitter=0.15)
        assert p.shape == (100,)
        assert abs(float(p.sum().item()) - 1.0) < 1e-5
        assert float(p.max().item()) < 0.8

        # Isolated RNG determinism
        random.seed(9999)
        ds1 = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["train"], num_samples=32, seed=42)
        random.seed(12345)
        ds2 = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["train"], num_samples=32, seed=42)
        for i in range(32):
            assert torch.allclose(ds1[i]["x"], ds2[i]["x"])
            assert torch.allclose(ds1[i]["y"], ds2[i]["y"])

    def test_continuous_arena_quadrant_and_determinism(self):
        train_c, val_c = get_arena_quadrant_partition()
        assert len(val_c) == 36
        assert len(train_c) == ARENA_SIZE * ARENA_SIZE - 36
        assert set(train_c).isdisjoint(set(val_c))

        b = blob_to_tensor(7, 8, jitter_r=0.12, jitter_c=-0.18)
        assert b.shape == (1, 16, 16)
        assert abs(float(b.sum().item()) - 1.0) < 1e-5
        assert float(b.max().item()) < 0.8

        random.seed(777)
        ds1 = ContinuousArenaDataset(SPLIT_PROGRAMS[0.33]["train"], num_samples=24, is_evaluation=True, seed=123)
        random.seed(888)
        ds2 = ContinuousArenaDataset(SPLIT_PROGRAMS[0.33]["train"], num_samples=24, is_evaluation=True, seed=123)
        for i in range(24):
            assert torch.allclose(ds1[i]["xs"], ds2[i]["xs"])
            assert torch.allclose(ds1[i]["yq"], ds2[i]["yq"])

    def test_domain_vaes_work_with_unmodified_neo(self):
        # Arithmetic 1D VAE + unmodified NeuralTheorizer (56,736 Executor, 55,430 Programmer)
        arith_vae = ArithmeticStateVAE(num_states=100, state_dim=32)
        neo_a = NeuralTheorizer(state_vae=arith_vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128)
        assert sum(p.numel() for p in neo_a.executor.parameters()) == 56736
        assert sum(p.numel() for p in neo_a.programmer.parameters()) == 55430

        x = torch.stack([state_to_perceptual_tensor(10), state_to_perceptual_tensor(20)])
        y = torch.stack([state_to_perceptual_tensor(11), state_to_perceptual_tensor(23)])
        res = neo_a.forward_train(x, y, K=4, temperature=0.3)
        assert res["best_recon_logits"].shape == (2, 1, 100)
        s_ok, t_ok, *_ = neo_a.evaluate_transfer_greedy(x, y, x, y, K=4)
        assert s_ok.shape == (2,) and t_ok.shape == (2,)

        # Equivariant-Linear Arithmetic 1D VAE + unmodified NeuralTheorizer
        arith_eq = EquivLinearArithmeticVAE(num_states=100, state_dim=32)
        neo_aeq = NeuralTheorizer(state_vae=arith_eq, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128)
        res_aeq = neo_aeq.forward_train(x, y, K=4, temperature=0.3)
        assert res_aeq["best_recon_logits"].shape == (2, 1, 100)

        # Arena 16x16 VAE + unmodified NeuralTheorizer
        arena_vae = ArenaStateVAE(grid_size=16, state_dim=32)
        neo_g = NeuralTheorizer(state_vae=arena_vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128)
        xb = torch.stack([blob_to_tensor(3, 4), blob_to_tensor(12, 12)])
        yb = torch.stack([blob_to_tensor(3, 5), blob_to_tensor(11, 12)])
        res_g = neo_g.forward_train(xb, yb, K=4, temperature=0.3)
        assert res_g["best_recon_logits"].shape == (2, 1, 16, 16)
