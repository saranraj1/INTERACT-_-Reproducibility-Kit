"""
Unit tests for INTERACT-1A Evaluator and Metrics modules.
Verifies:
1. Exact calculation of within-seed collateral degradation Delta_s = A(T) - A(T')
2. Sensitivity margin classifications (0.010, 0.025, 0.050)
3. R -> L alias diagnostic classification
4. First-error classification (pre-existing, local intervention, delayed propagation, no error)
5. Propagation analysis pre/post delta
6. 4-way outcome classification logic
"""

import os
import sys
import unittest
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact.metrics import compute_seed_metrics, aggregate_multiseed_results


class TestInteractMetrics(unittest.TestCase):

    def setUp(self):
        # Create synthetic transition records
        self.tf_records = []
        # 100 untouched steps under T: 70 correct -> acc = 0.70
        for i in range(100):
            self.tf_records.append({
                'seed': 42,
                'instance_id': f'inst_{i}',
                'category': 'unperturbed_control',
                'condition': 'T',
                'timestep': 0,
                'program': 'U',
                'primitive': 'U',
                'is_affected': False,
                'true_state': [5, 5],
                'pred_next_state': [4, 5] if i < 70 else [5, 5],
                'true_next_state': [4, 5],
                'correctness': (i < 70)
            })

        # 100 untouched steps under T': 68 correct -> acc = 0.68
        for i in range(100):
            self.tf_records.append({
                'seed': 42,
                'instance_id': f'inst_{i}',
                'category': 'unperturbed_control',
                'condition': 'T_prime',
                'timestep': 0,
                'program': 'U',
                'primitive': 'U',
                'is_affected': False,
                'true_state': [5, 5],
                'pred_next_state': [4, 5] if i < 68 else [5, 5],
                'true_next_state': [4, 5],
                'correctness': (i < 68)
            })

        # 50 affected R steps under T: 30 correct -> acc = 0.60
        for i in range(50):
            self.tf_records.append({
                'seed': 42,
                'instance_id': f'inst_aff_{i}',
                'category': 'perturbed_only',
                'condition': 'T',
                'timestep': 0,
                'program': 'R',
                'primitive': 'R',
                'is_affected': True,
                'true_state': [5, 5],
                'pred_next_state': [5, 6] if i < 30 else [5, 5],
                'true_next_state': [5, 6],
                'correctness': (i < 30)
            })

        # 50 affected R steps under T': 5 correct -> acc = 0.10
        # With alias diagnostics
        for i in range(50):
            follows_orig = (i < 35)  # 35 follow original R (0, +1)
            follows_inter = (35 <= i < 40)  # 5 follow intervened R (0, -1) -> correct under T'
            agrees_l = (i >= 45)  # 5 agree with learned L
            self.tf_records.append({
                'seed': 42,
                'instance_id': f'inst_aff_{i}',
                'category': 'perturbed_only',
                'condition': 'T_prime',
                'timestep': 0,
                'program': 'R',
                'primitive': 'R',
                'is_affected': True,
                'true_state': [5, 5],
                'pred_next_state': [5, 4] if follows_inter else ([5, 6] if follows_orig else [0, 0]),
                'true_next_state': [5, 4],
                'correctness': follows_inter,
                'alias_follows_orig_R': follows_orig,
                'alias_follows_inter_R': follows_inter,
                'alias_agrees_learned_L': agrees_l
            })

        # Synthetic trajectory records for first-error and propagation
        self.trajectory_records = [
            # Local intervention failure (t* == first_aff == 1)
            {
                'seed': 42,
                'instance_id': 'traj_1',
                'category': 'mixed',
                'program': 'URD',
                'program_length': 3,
                'R_position_class': 'middle',
                'first_affected_timestep': 1,
                'last_affected_timestep': 1,
                'start_state': [5, 5],
                'ol_endpoint_corr_T': True,
                'ol_endpoint_corr_T_prime': False,
                't_star': 1,
                'delta_t_star': 0,
                'failure_regime': 'local_intervention_failure',
                'ol_untouched_pre_correct': 1,
                'ol_untouched_pre_total': 1,
                'ol_untouched_post_correct': 0,
                'ol_untouched_post_total': 1
            },
            # Pre-existing error (t* == 0 < first_aff == 1)
            {
                'seed': 42,
                'instance_id': 'traj_2',
                'category': 'mixed',
                'program': 'URD',
                'program_length': 3,
                'R_position_class': 'middle',
                'first_affected_timestep': 1,
                'last_affected_timestep': 1,
                'start_state': [5, 5],
                'ol_endpoint_corr_T': False,
                'ol_endpoint_corr_T_prime': False,
                't_star': 0,
                'delta_t_star': -1,
                'failure_regime': 'pre_existing_error',
                'ol_untouched_pre_correct': 0,
                'ol_untouched_pre_total': 1,
                'ol_untouched_post_correct': 0,
                'ol_untouched_post_total': 1
            },
            # Delayed failure (t* == 2 > first_aff == 1)
            {
                'seed': 42,
                'instance_id': 'traj_3',
                'category': 'mixed',
                'program': 'URD',
                'program_length': 3,
                'R_position_class': 'middle',
                'first_affected_timestep': 1,
                'last_affected_timestep': 1,
                'start_state': [5, 5],
                'ol_endpoint_corr_T': True,
                'ol_endpoint_corr_T_prime': False,
                't_star': 2,
                'delta_t_star': 1,
                'failure_regime': 'delayed_propagation_failure',
                'ol_untouched_pre_correct': 1,
                'ol_untouched_pre_total': 1,
                'ol_untouched_post_correct': 0,
                'ol_untouched_post_total': 1
            },
            # No error (t* == None)
            {
                'seed': 42,
                'instance_id': 'traj_4',
                'category': 'mixed',
                'program': 'URD',
                'program_length': 3,
                'R_position_class': 'middle',
                'first_affected_timestep': 1,
                'last_affected_timestep': 1,
                'start_state': [5, 5],
                'ol_endpoint_corr_T': True,
                'ol_endpoint_corr_T_prime': True,
                't_star': None,
                'delta_t_star': None,
                'failure_regime': 'no_error',
                'ol_untouched_pre_correct': 1,
                'ol_untouched_pre_total': 1,
                'ol_untouched_post_correct': 1,
                'ol_untouched_post_total': 1
            }
        ]

    def test_paired_collateral_degradation(self):
        summary = compute_seed_metrics(self.tf_records, self.trajectory_records, seed=42)
        pm = summary['primary_metrics']
        self.assertAlmostEqual(pm['A_untouched_TF_T'], 0.70, places=4)
        self.assertAlmostEqual(pm['A_untouched_TF_Tp'], 0.68, places=4)
        self.assertAlmostEqual(pm['delta_collateral'], 0.02, places=4)
        self.assertAlmostEqual(pm['A_affected_TF_T'], 0.60, places=4)
        self.assertAlmostEqual(pm['A_affected_TF_Tp'], 0.10, places=4)
        # Locality index: (1 - 0.10) - (1 - 0.68) = 0.90 - 0.32 = 0.58
        self.assertAlmostEqual(pm['primitive_locality_index'], 0.58, places=4)

    def test_alias_diagnostics(self):
        summary = compute_seed_metrics(self.tf_records, self.trajectory_records, seed=42)
        ad = summary['alias_diagnostics']
        self.assertEqual(ad['total_R_timesteps'], 50)
        self.assertEqual(ad['follows_orig_R']['count'], 35)
        self.assertAlmostEqual(ad['follows_orig_R']['rate'], 0.70, places=4)
        self.assertEqual(ad['follows_intervened_R']['count'], 5)
        self.assertAlmostEqual(ad['follows_intervened_R']['rate'], 0.10, places=4)
        self.assertEqual(ad['agrees_with_learned_L']['count'], 5)
        self.assertAlmostEqual(ad['agrees_with_learned_L']['rate'], 0.10, places=4)

    def test_first_error_analysis(self):
        summary = compute_seed_metrics(self.tf_records, self.trajectory_records, seed=42)
        fe = summary['first_error_analysis']
        self.assertEqual(fe['total_category_c_trajectories'], 4)
        self.assertEqual(fe['regime_counts']['local_intervention_failure'], 1)
        self.assertEqual(fe['regime_counts']['pre_existing_error'], 1)
        self.assertEqual(fe['regime_counts']['delayed_propagation_failure'], 1)
        self.assertEqual(fe['regime_counts']['no_error'], 1)
        self.assertEqual(len(fe['delta_t_star']['values']), 3)

    def test_propagation_analysis(self):
        summary = compute_seed_metrics(self.tf_records, self.trajectory_records, seed=42)
        pa = summary['propagation_analysis']
        # Pre: 3 correct out of 4 -> 0.75
        self.assertAlmostEqual(pa['overall_pre_acc'], 0.75, places=4)
        # Post: 1 correct out of 4 -> 0.25
        self.assertAlmostEqual(pa['overall_post_acc'], 0.25, places=4)
        # Delta: 0.75 - 0.25 = 0.50
        self.assertAlmostEqual(pa['delta_propagation'], 0.50, places=4)

    def test_multiseed_aggregation_outcome_a(self):
        # 3 seeds with small degradation <= 0.025
        seed_summaries = [
            {
                'seed': 42,
                'primary_metrics': {'delta_collateral': 0.012, 'A_untouched_TF_T': 0.70, 'A_untouched_TF_Tp': 0.688, 'A_affected_TF_Tp': 0.05}
            },
            {
                'seed': 123,
                'primary_metrics': {'delta_collateral': 0.018, 'A_untouched_TF_T': 0.65, 'A_untouched_TF_Tp': 0.632, 'A_affected_TF_Tp': 0.04}
            },
            {
                'seed': 456,
                'primary_metrics': {'delta_collateral': 0.015, 'A_untouched_TF_T': 0.68, 'A_untouched_TF_Tp': 0.665, 'A_affected_TF_Tp': 0.06}
            }
        ]
        agg = aggregate_multiseed_results(seed_summaries)
        self.assertAlmostEqual(agg['paired_effect_summary']['mean_delta_collateral'], 0.015, places=4)
        self.assertTrue(agg['sensitivity_analysis']['0.025_primary_equiv']['all_seeds_within_margin'])
        self.assertIn("Outcome A", agg['outcome_classification']['outcome'])

    def test_multiseed_aggregation_outcome_b(self):
        # 3 seeds with large degradation > 0.025
        seed_summaries = [
            {
                'seed': 42,
                'primary_metrics': {'delta_collateral': 0.045, 'A_untouched_TF_T': 0.70, 'A_untouched_TF_Tp': 0.655, 'A_affected_TF_Tp': 0.05}
            },
            {
                'seed': 123,
                'primary_metrics': {'delta_collateral': 0.052, 'A_untouched_TF_T': 0.65, 'A_untouched_TF_Tp': 0.598, 'A_affected_TF_Tp': 0.04}
            },
            {
                'seed': 456,
                'primary_metrics': {'delta_collateral': 0.038, 'A_untouched_TF_T': 0.68, 'A_untouched_TF_Tp': 0.642, 'A_affected_TF_Tp': 0.06}
            }
        ]
        agg = aggregate_multiseed_results(seed_summaries)
        self.assertFalse(agg['sensitivity_analysis']['0.025_primary_equiv']['all_seeds_within_margin'])
        self.assertIn("Outcome B", agg['outcome_classification']['outcome'])


if __name__ == '__main__':
    unittest.main()
