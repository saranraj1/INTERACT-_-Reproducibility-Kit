"""Integration and edge-case tests for INTERACT-1A evaluator, metrics, manifest, and INTERACT-2 localization."""

import os
import tempfile
import unittest
import torch

from src.interact.evaluator import evaluate_manifest_instance
from src.interact.manifest import generate_manifest_for_seed, save_manifest
from src.interact.metrics import aggregate_multiseed_results, compute_seed_metrics
from src.interact2.baselines import run_baseline_b3_random_mutation
from src.interact2.detection import AnomalyDetector
from src.interact2.localization import AbductiveFaultLocalizer
from src.interact2.theory import Theory
from src.models.neo import NeuralTheorizer
from src.models.state_vae import StateVAE


class TestInteract1AEvaluatorAndEdges(unittest.TestCase):

    def test_interact1a_evaluator_end_to_end_latent_and_decoded(self):
        """F-14/F-16: Real evaluator executes both latent and decoded rollouts and feeds compute_seed_metrics."""
        torch.manual_seed(42)
        neo = NeuralTheorizer(state_vae=StateVAE(state_dim=32, beta=1e-5))
        mapping = {"U": 0, "R": 1, "D": 2, "L": 3}
        manifest = generate_manifest_for_seed(42)
        subset = manifest[:3] + manifest[200:203] + manifest[300:303]

        tf_all = []
        traj_all = []
        for inst in subset:
            res_lat = evaluate_manifest_instance(neo, inst, mapping, rollout_mode="latent")
            res_dec = evaluate_manifest_instance(neo, inst, mapping, rollout_mode="decoded")
            self.assertIn("tf_records", res_lat)
            self.assertIn("trajectory_record", res_lat)
            self.assertEqual(len(res_lat["tf_records"]), len(res_dec["tf_records"]))
            tf_all.extend(res_lat["tf_records"])
            traj_all.append(res_lat["trajectory_record"])

        summary = compute_seed_metrics(seed=42, tf_records=tf_all, trajectory_records=traj_all)
        self.assertIn("primary_metrics", summary)
        self.assertIn("delta_collateral", summary["primary_metrics"])

    def test_negative_delta_equivalence_rejected_twosided(self):
        """F-09: Negative delta beyond -0.025 (e.g. -0.025042) must FAIL two-sided equivalence bounds."""
        seeds = [
            {
                "seed": 42,
                "primary_metrics": {
                    "delta_collateral": 0.005,
                    "A_untouched_TF_T": 0.10,
                    "A_untouched_TF_Tp": 0.095,
                    "A_affected_TF_Tp": 0.02,
                },
            },
            {
                "seed": 456,
                "primary_metrics": {
                    "delta_collateral": -0.025042,
                    "A_untouched_TF_T": 0.10,
                    "A_untouched_TF_Tp": 0.125042,
                    "A_affected_TF_Tp": 0.02,
                },
            },
        ]
        agg = aggregate_multiseed_results(seeds)
        sens = agg["sensitivity_analysis"]
        self.assertFalse(sens["0.010_strict"]["seed_checks"][456])
        self.assertFalse(sens["0.025_primary_equiv"]["seed_checks"][456])
        self.assertFalse(sens["0.025_primary_equiv"]["all_seeds_within_margin"])
        self.assertTrue(sens["0.050_relaxed"]["seed_checks"][456])

    def test_save_manifest_bare_filename(self):
        """F-25: save_manifest succeeds when passed a bare filename without directory prefix."""
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                save_manifest([{"instance_id": "test_1"}], "bare_manifest.json")
                self.assertTrue(os.path.exists(os.path.join(tmpdir, "bare_manifest.json")))
            finally:
                os.chdir(orig_cwd)

    def test_localization_zero_failure_uniform_and_b3_determinism(self):
        """F-23/F-25: Zero failures yields exact uniform 0.25 SCLR posterior; B3 mutation is seed-deterministic."""
        torch.manual_seed(0)
        neo = NeuralTheorizer(state_vae=StateVAE(state_dim=32, beta=1e-5))
        theory = Theory(model=neo, mapping={"U": 0, "R": 1, "D": 2, "L": 3}, seed=42)

        t1 = run_baseline_b3_random_mutation(theory, seed=99)
        t2 = run_baseline_b3_random_mutation(theory, seed=99)
        self.assertEqual(set(t1.action_embeddings.keys()), set(t2.action_embeddings.keys()))
        for act, z1 in t1.action_embeddings.items():
            self.assertTrue(torch.equal(z1, t2.action_embeddings[act]))

        localizer = AbductiveFaultLocalizer(theory)
        res = localizer.localize([], is_teacher_forced=True)
        self.assertEqual(res["confidence"], 0.25)
        self.assertIsNone(res["culprit"])
        self.assertFalse(res["is_confident"])
        for p in ("U", "R", "D", "L"):
            self.assertEqual(res["posterior"][p], 0.25)

    def test_streaming_cusum_accumulates_across_single_step_traces(self):
        """F-06: Streaming monitor_traces_stream accumulates CUSUM across length-1 anomaly steps."""
        import torch.nn as nn

        class _OracleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))
                self.embs = torch.tensor(
                    [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]], dtype=torch.float32
                )
                self.codebook = type("_CB", (), {"get_embedding": lambda _s, idx: self.embs[idx.squeeze().long()]})()

            def encode(self, x):
                nz = (x[0, 0] > 0.5).nonzero(as_tuple=False)[0]
                return nz.float().unsqueeze(0)

            def executor(self, s, z):
                return s + z.view(1, 2)

            def decode(self, s):
                dist = torch.full((1, 1, 10, 10), 1e-5)
                r = int(torch.clamp(torch.round(s[0, 0]), 0, 9).item())
                c = int(torch.clamp(torch.round(s[0, 1]), 0, 9).item())
                dist[0, 0, r, c] = 0.999
                return dist

        theory = Theory(model=_OracleModel(), mapping={"U": 0, "R": 1, "D": 2, "L": 3}, seed=42)
        det = AnomalyDetector(theory, k_ref=2.5, tau_detect=2.0)

        # Each wrong R->L step yields delta ~3.7 -> gain ~1.2; 1 step alone fails (<2.0), stream triggers on step 2
        single = [{"program": "R", "states": [[1, 1], [1, 0]]}]
        flag_1, _, _ = det.monitor_traces_stream(single)
        self.assertFalse(flag_1)

        flag_2, step_2, hist = det.monitor_traces_stream(single * 2)
        self.assertTrue(flag_2)
        self.assertEqual(step_2, 1)
        self.assertGreaterEqual(hist[-1], 2.0)


if __name__ == "__main__":
    unittest.main()
