"""
Unit tests for INTERACT-1A Manifest Generator.
Verifies category counts, program composition, position stratification, and paired trajectories.
"""

import sys
import os
import unittest

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact.manifest import (
    generate_manifest_for_seed,
    validate_manifest,
)


class TestInteractManifest(unittest.TestCase):

    def setUp(self):
        self.manifest_42 = generate_manifest_for_seed(42)

    def test_total_and_category_counts(self):
        """Verify 600 total instances with exact 200/100/300 split."""
        val = validate_manifest(self.manifest_42)
        self.assertTrue(val['valid'])
        self.assertEqual(val['total_instances'], 600)
        self.assertEqual(val['category_counts']['unperturbed_control'], 200)
        self.assertEqual(val['category_counts']['perturbed_only'], 100)
        self.assertEqual(val['category_counts']['mixed'], 300)

    def test_r_position_stratification(self):
        """Verify Category C has exactly 100 R-first, 100 R-middle, 100 R-last."""
        val = validate_manifest(self.manifest_42)
        self.assertEqual(val['r_position_counts']['first'], 100)
        self.assertEqual(val['r_position_counts']['middle'], 100)
        self.assertEqual(val['r_position_counts']['last'], 100)
        self.assertEqual(val['r_position_counts']['none'], 200)
        self.assertEqual(val['r_position_counts']['all'], 100)

    def test_category_a_trajectory_identity(self):
        """Verify Category A trajectories are strictly identical between T and T'."""
        cat_a = [inst for inst in self.manifest_42 if inst['category'] == 'unperturbed_control']
        for inst in cat_a:
            self.assertEqual(inst['original_trajectory'], inst['intervened_trajectory'])
            self.assertEqual(inst['original_endpoint'], inst['intervened_endpoint'])
            self.assertNotIn('R', inst['program'])

    def test_category_b_affected(self):
        """Verify Category B instances contain exclusively R."""
        cat_b = [inst for inst in self.manifest_42 if inst['category'] == 'perturbed_only']
        for inst in cat_b:
            self.assertTrue(all(p == 'R' for p in inst['program']))
            self.assertEqual(inst['R_count'], len(inst['program']))
            self.assertEqual(inst['affected_timestep_indices'], list(range(len(inst['program']))))

    def test_category_c_pre_intervention_identity(self):
        """Verify untouched steps before first R have identical state histories in T and T'."""
        cat_c = [inst for inst in self.manifest_42 if inst['category'] == 'mixed']
        for inst in cat_c:
            first_aff = inst['first_affected_timestep']
            # States up to and including s_{first_aff} must be identical because only untouched actions occurred
            self.assertEqual(
                inst['original_trajectory'][:first_aff + 1],
                inst['intervened_trajectory'][:first_aff + 1],
                f"Pre-intervention divergence in {inst['instance_id']} with program {inst['program']}"
            )

    def test_determinism_and_seed_independence(self):
        """Verify manifest generation is deterministic for same seed and distinct across seeds."""
        manifest_42_repeat = generate_manifest_for_seed(42)
        self.assertEqual(self.manifest_42, manifest_42_repeat)

        manifest_123 = generate_manifest_for_seed(123)
        self.assertNotEqual(
            [inst['program'] for inst in self.manifest_42],
            [inst['program'] for inst in manifest_123]
        )

    def test_json_schema_fields(self):
        """Verify all required fields exist on every instance."""
        required_fields = {
            "instance_id", "seed", "intervention_id", "affected_primitive",
            "original_vector", "intervened_vector", "boundary_semantics",
            "program", "category", "program_length", "starting_state",
            "original_trajectory", "intervened_trajectory", "original_endpoint",
            "intervened_endpoint", "affected_timestep_indices",
            "unaffected_timestep_indices", "first_affected_timestep",
            "last_affected_timestep", "R_count", "R_position_class",
            "unaffected_pre_indices", "unaffected_post_indices"
        }
        for inst in self.manifest_42:
            self.assertEqual(set(inst.keys()), required_fields)


if __name__ == '__main__':
    unittest.main()
