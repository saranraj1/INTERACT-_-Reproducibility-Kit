"""
Comprehensive Unit Tests for INTERACT-2 Components.
Covers items 1 to 18 of Section 22 specification:
1. CUSUM calculation
2. Threshold calibration
3. Coordinate discrepancy
4. NLL calculation
5. SCLR calculation
6. First-failure masking
7. Localization confidence
8. Tier-1 enumeration
9. Tier-1 tie-breaking
10. Tier-2 enumeration
11. Tier-2 composition execution
12. Tier-3 trainable-parameter isolation (CRITICAL PEFT check)
13. Manifold regularizer
14. Rollback behavior
15. Regression gate
16. Generalization gate
17. Abstention triggers
18. Spatial disjointness
"""

import os
import sys
import unittest
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models.neo import NeuralTheorizer
from src.models.state_vae import StateVAE
from src.interact2.theory import Theory
from src.interact2.detection import compute_step_residual, calibrate_cusum_threshold, AnomalyDetector
from src.interact2.localization import AbductiveFaultLocalizer
from src.interact2.search import AGMHypothesisSearch
from src.interact2.verification import VerificationGate, check_contradictory_evidence
from src.interact2.dataset import (
    PartitionedGridWorldDataset
)


class DummyMockModel(torch.nn.Module):
    """Deterministic mock model for rapid, standalone unit testing."""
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


class TestInteract2Components(unittest.TestCase):

    def setUp(self):
        # Create a mock Theory instance
        self.mock_model = DummyMockModel()
        self.mock_mapping = {'U': 0, 'R': 1, 'D': 2, 'L': 3}
        self.theory = Theory(model=self.mock_model, mapping=self.mock_mapping, seed=42)

    # -------------------------------------------------------------
    # 1. CUSUM CALCULATION & RESIDUAL
    # -------------------------------------------------------------
    def test_01_cusum_calculation(self):
        detector = AnomalyDetector(self.theory, k_ref=0.5, tau_detect=2.0)
        # Residual = 0.0 -> CUSUM stays 0 (1, 1) + U -> (0, 1)
        detector.process_step((1, 1), 'U', (0, 1))
        self.assertEqual(detector.s_cusum, 0.0)

        # Large residual -> CUSUM accumulates
        # Model predicts (1, 1) + R -> (1, 2). Target is (9, 9)
        detector.process_step((1, 1), 'R', (9, 9))
        self.assertGreater(detector.s_cusum, 0.0)

    # -------------------------------------------------------------
    # 2. THRESHOLD CALIBRATION
    # -------------------------------------------------------------
    def test_02_threshold_calibration(self):
        stationary_trajectories = [
            {'program': 'U', 'states': [[0, 0], [0, 0]]},
            {'program': 'D', 'states': [[0, 0], [0, 0]]}
        ]
        calib = calibrate_cusum_threshold(self.theory, stationary_trajectories, quantile=0.999)
        self.assertIn('tau_detect', calib)
        self.assertIn('k_ref', calib)
        self.assertGreaterEqual(calib['tau_detect'], 0.50)

    # -------------------------------------------------------------
    # 3. COORDINATE DISCREPANCY
    # -------------------------------------------------------------
    def test_03_coordinate_discrepancy(self):
        # Mock decode predicts (0, 0).
        # Target (0, 0) -> error 0.0
        delta, d_coord, _ = compute_step_residual(self.theory, (0, 0), 'U', (0, 0))
        self.assertEqual(d_coord, 0.0)
        # Target (5, 5) -> error 1.0
        delta2, d_coord2, _ = compute_step_residual(self.theory, (0, 0), 'U', (5, 5))
        self.assertEqual(d_coord2, 1.0)

    # -------------------------------------------------------------
    # 4. NLL CALCULATION
    # -------------------------------------------------------------
    def test_04_nll_calculation(self):
        # True pos (0, 0) has high prob (0.99) -> low NLL
        _, _, nll_low = compute_step_residual(self.theory, (0, 0), 'U', (0, 0))
        # True pos (5, 5) has low prob (~0.0001) -> high NLL
        _, _, nll_high = compute_step_residual(self.theory, (0, 0), 'U', (5, 5))
        self.assertLess(nll_low, nll_high)

    # -------------------------------------------------------------
    # 5. SCLR CALCULATION
    # -------------------------------------------------------------
    def test_05_sclr_calculation(self):
        localizer = AbductiveFaultLocalizer(self.theory, confidence_threshold=0.80)
        # Create traces where 'R' fails 100% of the time, and other actions pass 100%
        traces = [
            {'program': 'RU', 'states': [[0, 0], [9, 9], [9, 9]]},
            {'program': 'RD', 'states': [[0, 0], [9, 9], [9, 9]]}
        ]
        res = localizer.localize(traces, is_teacher_forced=True)
        self.assertIn('lambda_scores', res)
        # Lambda for R should be highest
        self.assertGreater(res['lambda_scores']['R'], res['lambda_scores']['U'])
        self.assertGreater(res['lambda_scores']['R'], res['lambda_scores']['D'])

    # -------------------------------------------------------------
    # 6. FIRST-FAILURE MASKING
    # -------------------------------------------------------------
    def test_06_first_failure_masking(self):
        localizer = AbductiveFaultLocalizer(self.theory)
        # In open loop, steps after first divergence should be ignored
        traces = [
            {'program': 'RUD', 'states': [[0, 0], [9, 9], [9, 9], [9, 9]]}
        ]
        res_tf = localizer.localize(traces, is_teacher_forced=True)
        res_ol = localizer.localize(traces, is_teacher_forced=False)
        # In teacher-forced mode, U and D after R failure are still counted
        self.assertEqual(res_tf['counts_total']['U'], 1)
        self.assertEqual(res_tf['counts_total']['D'], 1)
        # In open loop, U and D occur after R fails (at t=0), so they should have 0 total counts
        self.assertEqual(res_ol['counts_total']['U'], 0)
        self.assertEqual(res_ol['counts_total']['D'], 0)
        self.assertEqual(res_ol['counts_total']['R'], 1)

    # -------------------------------------------------------------
    # 7. LOCALIZATION CONFIDENCE & ABSTENTION
    # -------------------------------------------------------------
    def test_07_localization_confidence(self):
        localizer = AbductiveFaultLocalizer(self.theory, confidence_threshold=0.80)
        # Strong evidence on R: R fails, while U, D, L succeed
        traces = [
            {'program': 'R', 'states': [[1, 1], [9, 9]]} for _ in range(10)
        ] + [
            {'program': 'U', 'states': [[1, 1], [0, 1]]} for _ in range(5)
        ] + [
            {'program': 'D', 'states': [[1, 1], [2, 1]]} for _ in range(5)
        ] + [
            {'program': 'L', 'states': [[1, 1], [1, 0]]} for _ in range(5)
        ]
        res = localizer.localize(traces, is_teacher_forced=True)
        self.assertTrue(res['is_confident'])
        self.assertEqual(res['culprit'], 'R')

        # Balanced evidence (ambiguous between U and D)
        traces_ambig = [
            {'program': 'U', 'states': [[1, 1], [9, 9]]},
            {'program': 'D', 'states': [[1, 1], [9, 9]]}
        ]
        res_ambig = localizer.localize(traces_ambig, is_teacher_forced=True)
        self.assertFalse(res_ambig['is_confident'])
        self.assertIsNone(res_ambig['culprit'])

    # -------------------------------------------------------------
    # 8. TIER 1 ENUMERATION & 9. TIE-BREAKING
    # -------------------------------------------------------------
    def test_08_09_tier1_search_and_tiebreak(self):
        searcher = AGMHypothesisSearch(self.theory, adapt_tolerance=0.05)
        # Culprit R intervened to move left: (r, c) -> (r, c-1).
        # Token 3 ('L') predicts (r, c-1).
        adapt_data = [((2, 2), (2, 1)), ((3, 3), (3, 2))]
        res = searcher.search_tier1('R', adapt_data)
        self.assertTrue(res['success'])
        self.assertEqual(res['tier'], 1)
        self.assertEqual(res['selected_code'], 3)

    # -------------------------------------------------------------
    # 10. TIER 2 ENUMERATION & 11. MACRO EXECUTION
    # -------------------------------------------------------------
    def test_10_11_tier2_composition(self):
        searcher = AGMHypothesisSearch(self.theory, adapt_tolerance=0.05)
        # Primitives: 2 is D (+1, 0), 1 is R (0, +1).
        # Composition of D then R produces (+1, +1): (1, 1) -> (2, 2)
        adapt_data = [((1, 1), (2, 2))]
        res = searcher.search_tier2('R', adapt_data)
        self.assertTrue(res['success'])
        self.assertEqual(res['tier'], 2)
        self.assertIn(res['macro_pair'], [(1, 2), (2, 1)])

    # -------------------------------------------------------------
    # 12. TIER 3 PARAMETER ISOLATION (CRITICAL PEFT SAFETY CHECK)
    # -------------------------------------------------------------
    def test_12_tier3_parameter_isolation(self):
        # Load real frozen checkpoint or verify model parameters
        state_vae = StateVAE(state_dim=32, beta=1e-5)
        real_neo = NeuralTheorizer(
            state_vae=state_vae, state_dim=32, action_dim=16,
            hidden_dim=32, ff_dim=128, num_primitives=6
        )
        real_theory = Theory(model=real_neo, mapping={'U': 0, 'R': 1, 'D': 2, 'L': 3}, seed=42)

        # Verify all parameters in real_neo are frozen
        for name, param in real_theory.model.named_parameters():
            self.assertFalse(param.requires_grad, f"Parameter {name} is NOT frozen!")

        # Run Tier 3 search step
        searcher = AGMHypothesisSearch(real_theory, adapt_tolerance=0.05, tier3_max_steps=2)
        adapt_data = [((1, 1), (1, 2))]
        res = searcher.search_tier3('R', adapt_data)
        self.assertIn('tier', res)

        # Check again: ABSOLUTELY ZERO model parameters must have gradients or be modified
        for name, param in real_theory.model.named_parameters():
            self.assertFalse(param.requires_grad, f"Parameter {name} was un-frozen during Tier 3!")
            self.assertIsNone(param.grad, f"Parameter {name} accumulated gradients!")

    # -------------------------------------------------------------
    # 13. MANIFOLD REGULARIZER & 14. ROLLBACK
    # -------------------------------------------------------------
    def test_13_14_manifold_regularizer_and_rollback(self):
        searcher = AGMHypothesisSearch(self.theory, adapt_tolerance=0.0001, tier3_max_steps=2)
        # Impossible target that cannot be converged to in 2 steps
        adapt_data = [((1, 1), (9, 9)), ((2, 2), (8, 8))]
        res = searcher.search_tier3('R', adapt_data)
        # Should cleanly rollback and return success=False
        self.assertFalse(res['success'])
        self.assertEqual(res['failure_reason'], 'ERR_T3_DIVERGE')

    # -------------------------------------------------------------
    # 15. REGRESSION GATE & 16. GENERALIZATION GATE
    # -------------------------------------------------------------
    def test_15_16_verification_gates(self):
        verifier = VerificationGate(equiv_margin=0.025, generalization_threshold=0.50)
        base_theory = self.theory
        cand_theory = self.theory.clone()
        cand_theory.apply_tier1_realiasing('R', 3) # R -> L (predicts c-1)

        # Mock regression bank: untouched primitives (U)
        regress_bank = [{'start_pos': [2, 2], 'action': 'U', 'target_pos': [1, 2]}]
        # Mock generalization transitions: affected primitive (R intervened to move left)
        gen_transitions = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [2, 1]}]

        res = verifier.verify_candidate(base_theory, cand_theory, 'R', regress_bank, gen_transitions)
        self.assertTrue(res['verified'])
        self.assertEqual(res['status'], 'COMMIT')

        # Failing generalization: target (9, 9)
        gen_fail = [{'start_pos': [2, 2], 'action': 'R', 'target_pos': [9, 9]}]
        res_fail = verifier.verify_candidate(base_theory, cand_theory, 'R', regress_bank, gen_fail)
        self.assertFalse(res_fail['verified'])
        self.assertEqual(res_fail['failure_reason'], 'ERR_VER_OVERFIT')

    # -------------------------------------------------------------
    # 17. ABSTENTION ON CONTRADICTION
    # -------------------------------------------------------------
    def test_17_contradictory_evidence_abstention(self):
        contradictory = [((2, 2), (2, 3)), ((2, 2), (3, 2))]
        self.assertTrue(check_contradictory_evidence(contradictory))

        consistent = [((2, 2), (2, 3)), ((3, 3), (3, 4))]
        self.assertFalse(check_contradictory_evidence(consistent))

    # -------------------------------------------------------------
    # 18. SPATIAL DISJOINTNESS
    # -------------------------------------------------------------
    def test_18_spatial_disjointness(self):
        dataset = PartitionedGridWorldDataset(seed=42)
        s_adapt = set(dataset.s_adapt_all)
        s_test = set(dataset.s_test_all)

        self.assertEqual(len(s_adapt), 50)
        self.assertEqual(len(s_test), 50)
        self.assertTrue(s_adapt.isdisjoint(s_test), "S_adapt and S_test OVERLAP!")
        # Check rows
        for r, c in s_adapt:
            self.assertLess(r, 5)
        for r, c in s_test:
            self.assertGreaterEqual(r, 5)


if __name__ == '__main__':
    unittest.main()
