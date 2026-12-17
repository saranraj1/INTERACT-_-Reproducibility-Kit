"""Tests for dataset RNG isolation, YAML config strictness, VAE freezing isolation, and regression splits."""

import random
import unittest
import yaml
import torch

from scripts.run_gridworld_experiment import _clone_frozen_vae, validate_experiment_config
from src.data.gridworld import SPLIT_PROGRAMS, GridWorldDataset, generate_length_ood_programs
from src.interact2.dataset import PartitionedGridWorldDataset, generate_regression_bank
from src.models.state_vae import StateVAE
from src.utils.paths import resolve_reproduction_root


class TestDataDeterminismAndConfigs(unittest.TestCase):

    def test_gridworld_dataset_bitwise_determinism_against_global_random(self):
        """F-08: Seeded GridWorldDataset must remain bitwise deterministic even if global random shifts."""
        progs = SPLIT_PROGRAMS[0.33]["train"]
        ds1 = GridWorldDataset(progs, num_samples=32, is_evaluation=True, seed=42)
        len1 = generate_length_ood_programs(num_programs=20, seed=142)

        # Pollute global random state
        for _ in range(50):
            random.random()

        ds2 = GridWorldDataset(progs, num_samples=32, is_evaluation=True, seed=42)
        len2 = generate_length_ood_programs(num_programs=20, seed=142)

        self.assertEqual(len1, len2)
        for a, b in zip(ds1.data, ds2.data):
            self.assertEqual(a["program"], b["program"])
            self.assertTrue(torch.equal(a["xs"], b["xs"]))
            self.assertTrue(torch.equal(a["ys"], b["ys"]))
            self.assertTrue(torch.equal(a["xq"], b["xq"]))
            self.assertTrue(torch.equal(a["yq"], b["yq"]))

    def test_yaml_configs_schema_validation_and_unknown_rejection(self):
        """F-18: All repo YAML configs satisfy strict schema, and unknown keys raise ValueError."""
        cfg_dir = resolve_reproduction_root() / "configs"
        for name in (
            "gridworld_alpha033.yaml",
            "gridworld_alpha066.yaml",
            "gridworld_alpha100.yaml",
            "gridworld_smoke.yaml",
        ):
            with open(cfg_dir / name, "r") as f:
                cfg = yaml.safe_load(f)
            validate_experiment_config(cfg)

            bad = dict(cfg)
            bad["typo_unused_param"] = 123
            with self.assertRaises(ValueError):
                validate_experiment_config(bad)

    def test_clone_frozen_vae_isolation(self):
        """F-18: Cloning StateVAE prevents cross-contamination across baseline models."""
        vae = StateVAE(state_dim=32, beta=1e-5)
        before = vae.encoder.fc_mu.weight.detach().clone()

        c1 = _clone_frozen_vae(vae)
        for p in c1.parameters():
            self.assertFalse(p.requires_grad)

        with torch.no_grad():
            vae.encoder.fc_mu.weight.add_(10.0)
        self.assertTrue(torch.equal(c1.encoder.fc_mu.weight, before))

    def test_regression_bank_exact_100_100_and_rollout_length_range(self):
        """F-25: generate_regression_bank produces exact 100/100 split & rollout programs honor length range."""
        bank = generate_regression_bank(42, total_samples=200)
        self.assertEqual(len(bank), 200)
        n_int = sum(1 for item in bank if item["region"] == "interior")
        n_bnd = sum(1 for item in bank if item["region"] == "boundary")
        self.assertEqual(n_int, 100)
        self.assertEqual(n_bnd, 100)

        ds = PartitionedGridWorldDataset(seed=42)
        progs = ds.generate_rollout_stability_programs(n_programs=20, program_length_range=(4, 7))
        for item in progs:
            self.assertGreaterEqual(len(item["program"]), 4)
            self.assertLessEqual(len(item["program"]), 7)


if __name__ == "__main__":
    unittest.main()
