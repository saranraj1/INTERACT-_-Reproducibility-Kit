"""
Unit Tests for INTERACT-2 Pipeline Orchestrator, Negative Controls, and Manifest Generation.
Covers Section 14 (Negative Controls), Section 20 (Manifest Generation), and Section 22 (Items 19-20).
"""

import unittest
import os
import sys
import tempfile
import json
import torch
import torch.nn as nn

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact2.theory import Theory
from src.interact2.detection import AnomalyDetector
from src.interact2.localization import AbductiveFaultLocalizer
from src.interact2.search import AGMHypothesisSearch
from src.interact2.verification import VerificationGate
from src.interact2.pipeline import TheoryRevisionPipeline
from src.interact2.manifest import generate_interact2_manifest


class DummyMockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_primitives = 6
        self.state_dim = 32
        self.action_dim = 16
        # Embeddings: 0: U (-1, 0), 1: R (0, 1), 2: D (1, 0), 3: L (0, -1), 4: (0, 0), 5: (2, 0)
        self.embeddings = torch.zeros(6, 16)
        self.embeddings[0, 0:2] = torch.tensor([-1.0, 0.0])
        self.embeddings[1, 0:2] = torch.tensor([0.0, 1.0])
        self.embeddings[2, 0:2] = torch.tensor([1.0, 0.0])
        self.embeddings[3, 0:2] = torch.tensor([0.0, -1.0])
        self.embeddings[4, 0:2] = torch.tensor([0.0, 0.0])
        self.embeddings[5, 0:2] = torch.tensor([2.0, 0.0])

        class DummyCodebook:
            def __init__(self, embs):
                self.embs = embs
            def get_embedding(self, idx_tensor):
                idx = idx_tensor.squeeze().long()
                return self.embs[idx]

        self.codebook = DummyCodebook(self.embeddings)

    def encode(self, x):
        b = x.shape[0]
        s = torch.zeros(b, 32)
        for i in range(b):
            nz = (x[i, 0] > 0.5).nonzero(as_tuple=False)
            if len(nz) > 0:
                s[i, 0] = nz[0, 0].float()
                s[i, 1] = nz[0, 1].float()
        return s

    def decode(self, s):
        b = s.shape[0]
        dist = torch.ones(b, 1, 10, 10) * (0.001 / 99.0)
        for i in range(b):
            r = int(torch.clamp(torch.round(s[i, 0]), 0, 9).item())
            c = int(torch.clamp(torch.round(s[i, 1]), 0, 9).item())
            dist[i, 0, r, c] = 0.999
        return dist

    def executor(self, s, z):
        b = s.shape[0]
        z_flat = z.view(b, -1)
        s_next = s.clone()
        s_next[:, 0] += z_flat[:, 0]
        s_next[:, 1] += z_flat[:, 1]
        return s_next


class TestInteract2Pipeline(unittest.TestCase):

    def setUp(self):
        self.mock_model = DummyMockModel()
        self.mock_mapping = {'U': 0, 'R': 1, 'D': 2, 'L': 3}
        self.theory = Theory(model=self.mock_model, mapping=self.mock_mapping, seed=42)

        self.detector = AnomalyDetector(self.theory, k_ref=0.5, tau_detect=1.5)
        self.localizer = AbductiveFaultLocalizer(self.theory, confidence_threshold=0.80)
        self.searcher = AGMHypothesisSearch(self.theory, adapt_tolerance=0.05)
        self.verifier = VerificationGate(equiv_margin=0.025, generalization_threshold=0.50)

        self.pipeline = TheoryRevisionPipeline(
            base_theory=self.theory,
            detector=self.detector,
            localizer=self.localizer,
            searcher=self.searcher,
            verifier=self.verifier
        )

    # -------------------------------------------------------------
    # 19. NEGATIVE CONTROLS
    # -------------------------------------------------------------

    def test_19_control_1_inertia(self):
        """
        Negative Control 1: Inertia Test.
        Unchanged environment -> 0 anomaly, 0 edits, status='COMMIT' (no-op).
        """
        traces = [
            {'program': 'U', 'states': [[1, 1], [0, 1]]},
            {'program': 'R', 'states': [[1, 1], [1, 2]]}
        ]
        adapt_data = [((1, 1), (1, 2)), ((2, 2), (2, 3)), ((3, 3), (3, 4))]
        regress_bank = [{'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]}]
        gen_transitions = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [2, 3]}]

        result = self.pipeline.run_revision_cycle(
            observation_traces=traces,
            adaptation_transitions=adapt_data,
            regression_bank=regress_bank,
            heldout_test_transitions=gen_transitions,
            scenario_name="negative_control_inertia"
        )

        self.assertFalse(result.anomaly_detected)
        self.assertEqual(result.status, 'COMMIT')
        self.assertEqual(result.tier_name, 'NO_OP_INERTIA')
        self.assertEqual(result.param_cost, 0)
        self.assertEqual(result.theory.mapping, self.theory.mapping)

    def test_19_control_2_specificity(self):
        """
        Negative Control 2: Specificity Test.
        Wrong-token injection -> candidate revision rejected, 0 committed edits.
        """
        traces = [
            {'program': 'R', 'states': [[1, 1], [9, 9]]} for _ in range(10)
        ] + [
            {'program': 'U', 'states': [[1, 1], [0, 1]]} for _ in range(5)
        ] + [
            {'program': 'D', 'states': [[1, 1], [2, 1]]} for _ in range(5)
        ] + [
            {'program': 'L', 'states': [[1, 1], [1, 0]]} for _ in range(5)
        ]

        adapt_data = [((1, 1), (9, 9)), ((2, 2), (9, 9)), ((3, 3), (9, 9))]
        regress_bank = [{'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]}]
        gen_transitions = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [9, 9]}]

        searcher_short = AGMHypothesisSearch(self.theory, adapt_tolerance=0.05, tier3_max_steps=2)
        pipeline_spec = TheoryRevisionPipeline(
            base_theory=self.theory,
            detector=self.detector,
            localizer=self.localizer,
            searcher=searcher_short,
            verifier=self.verifier
        )

        result = pipeline_spec.run_revision_cycle(
            observation_traces=traces,
            adaptation_transitions=adapt_data,
            regression_bank=regress_bank,
            heldout_test_transitions=gen_transitions,
            scenario_name="negative_control_specificity"
        )

        self.assertEqual(result.status, 'ABSTAIN')
        self.assertEqual(result.failure_code, 'ABSTAIN_EXPRESSIVITY_LIMIT')
        self.assertEqual(result.theory.mapping, self.theory.mapping)

    def test_19_control_3_irrelevant_evidence(self):
        """
        Negative Control 3: Irrelevant Evidence Test.
        Only untouched primitives (U, D, L) observed.
        Expected: NO_FAULT_DETECTED, 0 edits.
        """
        traces = [
            {'program': 'U', 'states': [[1, 1], [0, 1]]},
            {'program': 'D', 'states': [[1, 1], [2, 1]]},
            {'program': 'L', 'states': [[1, 1], [1, 0]]}
        ]
        adapt_data = [((1, 1), (0, 1)), ((2, 2), (1, 2)), ((3, 3), (2, 3))]
        regress_bank = [{'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]}]
        gen_transitions = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [2, 3]}]

        result = self.pipeline.run_revision_cycle(
            observation_traces=traces,
            adaptation_transitions=adapt_data,
            regression_bank=regress_bank,
            heldout_test_transitions=gen_transitions,
            scenario_name="negative_control_irrelevant"
        )

        self.assertFalse(result.anomaly_detected)
        self.assertEqual(result.status, 'COMMIT')
        self.assertEqual(result.tier_name, 'NO_OP_INERTIA')
        self.assertEqual(result.theory.mapping, self.theory.mapping)

    def test_19_control_4_starvation(self):
        """
        Negative Control 4: Starvation Test.
        N_adapt = 1 (< 3).
        Expected: ABSTAIN_INSUFFICIENT_EVIDENCE.
        """
        traces = [{'program': 'R', 'states': [[1, 1], [9, 9]]}]
        adapt_data = [((1, 1), (1, 0))]  # Exactly 1 sample (< 3)
        regress_bank = [{'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]}]
        gen_transitions = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [2, 1]}]

        result = self.pipeline.run_revision_cycle(
            observation_traces=traces,
            adaptation_transitions=adapt_data,
            regression_bank=regress_bank,
            heldout_test_transitions=gen_transitions,
            scenario_name="negative_control_starvation"
        )

        self.assertEqual(result.status, 'ABSTAIN')
        self.assertEqual(result.failure_code, 'ABSTAIN_INSUFFICIENT_EVIDENCE')
        self.assertEqual(result.theory.mapping, self.theory.mapping)

    # -------------------------------------------------------------
    # 20. MANIFEST GENERATION
    # -------------------------------------------------------------

    def test_20_manifest_generation(self):
        """
        Verify that experiment manifests are generated with all required scientific metadata.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "test_manifest.json")
            calib_meta = {
                "calibration_dataset": "stationary_val_N600",
                "n_trajectories": 600,
                "residual_mean": 0.001,
                "residual_std": 0.002,
                "k_ref": 0.002,
                "tau_detect": 0.005,
                "calibration_seed": 42
            }
            results_summary = {
                "scenario": "scenario1_aliased",
                "n_adapt": 10,
                "status": "COMMIT",
                "tier": 1,
                "acc_generalization": 1.0,
                "delta_regress": 0.0
            }
            neg_controls = {
                "inertia": "PASS",
                "specificity": "PASS",
                "irrelevant_evidence": "PASS",
                "starvation": "PASS"
            }

            manifest = generate_interact2_manifest(
                experiment_id="TEST_EXP_001",
                seed=42,
                scenario="scenario1_aliased",
                checkpoint_dir="reproduction/checkpoints",
                calibration_metadata=calib_meta,
                results_summary=results_summary,
                negative_control_results=neg_controls,
                output_path=out_file
            )

            self.assertEqual(manifest['experiment_id'], "TEST_EXP_001")
            self.assertTrue(os.path.exists(out_file))
            with open(out_file, 'r') as f:
                loaded = json.load(f)

            self.assertEqual(loaded['experiment_id'], "TEST_EXP_001")
            self.assertEqual(loaded['protocol_version'], "1.0 (Approved Formal Specification)")
            self.assertEqual(loaded['seed'], 42)
            self.assertEqual(loaded['hyperparameters']['alpha_disc'], 0.70)
            self.assertEqual(loaded['hyperparameters']['gamma_loc'], 0.80)
            self.assertEqual(loaded['hyperparameters']['epsilon_adapt_tol'], 0.05)
            self.assertEqual(loaded['hyperparameters']['epsilon_equiv'], 0.025)
            self.assertTrue(loaded['spatial_disjointness_verified'])

    # -------------------------------------------------------------
    # 21. END-TO-END PIPELINE SUCCESSFUL CYCLE (SCENARIO 1)
    # -------------------------------------------------------------

    def test_21_end_to_end_pipeline_success(self):
        """
        Verify end-to-end execution of Scenario 1:
        R intervention: (0, +1) -> (0, -1).
        Anomaly detected -> Localized to R -> Tier 1 Re-aliased to L (code 3) -> Verified -> Committed.
        """
        traces = [
            {'program': 'R', 'states': [[1, 1], [1, 0]]} for _ in range(10)
        ] + [
            {'program': 'U', 'states': [[1, 1], [0, 1]]} for _ in range(5)
        ] + [
            {'program': 'D', 'states': [[1, 1], [2, 1]]} for _ in range(5)
        ] + [
            {'program': 'L', 'states': [[1, 1], [1, 0]]} for _ in range(5)
        ]

        adapt_data = [((2, 2), (2, 1)), ((3, 3), (3, 2)), ((4, 4), (4, 3))]
        regress_bank = [{'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]}]
        gen_transitions = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [2, 1]}]

        result = self.pipeline.run_revision_cycle(
            observation_traces=traces,
            adaptation_transitions=adapt_data,
            regression_bank=regress_bank,
            heldout_test_transitions=gen_transitions,
            scenario_name="scenario1_aliased"
        )

        self.assertTrue(result.anomaly_detected)
        self.assertEqual(result.localized_culprit, 'R')
        self.assertEqual(result.tier_selected, 1)
        self.assertEqual(result.tier_name, 'TIER_1_REALIASING')
        self.assertEqual(result.status, 'COMMIT')
        self.assertTrue(result.verification_passed)
        self.assertEqual(result.outcome_code, 'OUTCOME_1_SUCCESS')
        self.assertEqual(result.theory.mapping['R'], 3)
        self.assertEqual(result.theory.mapping['U'], 0)
        self.assertEqual(result.theory.mapping['D'], 2)
        self.assertEqual(result.theory.mapping['L'], 3)

    # -------------------------------------------------------------
    # 22. EVALUATE_THEORY_ON_BANK CONTRACT & BASELINE INTEGRATION
    # -------------------------------------------------------------

    def test_22_evaluate_theory_on_bank_contract(self):
        """
        Verify that evaluate_theory_on_bank executes without AttributeError,
        returns a Python float, and produces a valid accuracy in [0.0, 1.0].
        """
        from scripts.run_interact2 import evaluate_theory_on_bank

        # Non-empty bank
        bank = [
            {'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]},
            {'start_pos': [2, 2], 'action': 'D', 'target_pos': [3, 2]},
            {'start_pos': [2, 2], 'action': 'L', 'target_pos': [2, 1]},
            {'start_pos': [2, 2], 'action': 'R', 'target_pos': [2, 3]}
        ]
        acc = evaluate_theory_on_bank(self.theory, bank)
        self.assertIsInstance(acc, float)
        self.assertTrue(0.0 <= acc <= 1.0)
        self.assertAlmostEqual(acc, 1.0)

        # Empty bank returns 1.0 float
        acc_empty = evaluate_theory_on_bank(self.theory, [])
        self.assertIsInstance(acc_empty, float)
        self.assertEqual(acc_empty, 1.0)

    def test_23_baseline_evaluation_path_integration(self):
        """
        Exercise the exact baseline evaluation path that previously crashed on theory.step().
        Verifies B0 (Frozen), B1 (Full FT), B2 (Naive PEFT), and B3 (Random Mutation)
        theories can all be evaluated via evaluate_theory_on_bank without AttributeError.
        """
        from scripts.run_interact2 import evaluate_theory_on_bank
        from src.interact2.baselines import (
            run_baseline_b0_frozen,
            run_baseline_b1_full_finetuning,
            run_baseline_b2_naive_peft,
            run_baseline_b3_random_mutation,
        )
        from src.models.neo import NeuralTheorizer
        from src.models.state_vae import StateVAE

        regress_bank = [
            {'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]},
            {'start_pos': [2, 2], 'action': 'D', 'target_pos': [3, 2]}
        ]

        # B0: Frozen baseline evaluation
        t_b0 = run_baseline_b0_frozen(self.theory)
        acc_reg_b0 = evaluate_theory_on_bank(t_b0, regress_bank)
        self.assertIsInstance(acc_reg_b0, float)
        self.assertTrue(0.0 <= acc_reg_b0 <= 1.0)

        # B1 & B2: Gradient-based fine-tuning / PEFT evaluation on real NeuralTheorizer
        adapt_data = [((1, 1), (1, 0)), ((2, 2), (2, 1))]
        neo_model = NeuralTheorizer(state_vae=StateVAE(state_dim=32, beta=1e-5))
        neo_theory = Theory(model=neo_model, mapping={'U': 0, 'R': 1, 'D': 2, 'L': 3}, seed=42)
        t_b1 = run_baseline_b1_full_finetuning(neo_theory, adapt_data, action='R', steps=2)
        acc_reg_b1 = evaluate_theory_on_bank(t_b1, regress_bank)
        self.assertTrue(0.0 <= acc_reg_b1 <= 1.0)

        t_b2 = run_baseline_b2_naive_peft(neo_theory, adapt_data, action='R', steps=2)
        acc_reg_b2 = evaluate_theory_on_bank(t_b2, regress_bank)
        self.assertTrue(0.0 <= acc_reg_b2 <= 1.0)

        # B3: Random mutation baseline evaluation
        t_b3 = run_baseline_b3_random_mutation(self.theory, seed=42)
        acc_reg_b3 = evaluate_theory_on_bank(t_b3, regress_bank)
        self.assertIsInstance(acc_reg_b3, float)
        self.assertTrue(0.0 <= acc_reg_b3 <= 1.0)

        # Also verify against real frozen checkpoint (read-only verification)
        ckpt_dir = os.path.join(repo_root, "checkpoints")
        if os.path.exists(os.path.join(ckpt_dir, "neo_alpha033_seed42.pt")):
            real_theory = Theory.load(42, ckpt_dir)
            acc_real = evaluate_theory_on_bank(real_theory, regress_bank)
            self.assertIsInstance(acc_real, float)
            self.assertTrue(0.0 <= acc_real <= 1.0)


if __name__ == '__main__':
    unittest.main()

