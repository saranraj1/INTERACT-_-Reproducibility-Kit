"""
Unit tests for INTERACT-1A Environment Dynamics.
Verifies original dynamics T, intervened dynamics T', and the R -> L identity.
"""

import sys
import os
import unittest

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact.environment import (
    GRID_SIZE,
    step_original,
    step_intervened,
    execute_trajectory_original,
    execute_trajectory_intervened,
    ORIGINAL_DELTAS,
    INTERVENED_DELTAS,
)


class TestInteractEnvironment(unittest.TestCase):

    def test_original_deltas(self):
        """Verify Table 6 original action primitives."""
        self.assertEqual(ORIGINAL_DELTAS['U'], (-1, 0))
        self.assertEqual(ORIGINAL_DELTAS['D'], (1, 0))
        self.assertEqual(ORIGINAL_DELTAS['L'], (0, -1))
        self.assertEqual(ORIGINAL_DELTAS['R'], (0, 1))

    def test_intervened_deltas(self):
        """Verify directional inversion intervention."""
        self.assertEqual(INTERVENED_DELTAS['U'], (-1, 0))
        self.assertEqual(INTERVENED_DELTAS['D'], (1, 0))
        self.assertEqual(INTERVENED_DELTAS['L'], (0, -1))
        self.assertEqual(INTERVENED_DELTAS['R'], (0, -1))

    def test_rl_alias_identity_all_states(self):
        """Verify exact mathematical identity: T'(s, R) == T(s, L) for all 100 states."""
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s = (r, c)
                intervened_r = step_intervened(s, 'R')
                original_l = step_original(s, 'L')
                self.assertEqual(
                    intervened_r, original_l,
                    f"R->L identity failed at state {s}: T'(s, R)={intervened_r} != T(s, L)={original_l}"
                )

    def test_untouched_primitives_invariant_all_states(self):
        """Verify T'(s, a) == T(s, a) for all a in {U, D, L} across all 100 states."""
        for a in ['U', 'D', 'L']:
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    s = (r, c)
                    s_orig = step_original(s, a)
                    s_inter = step_intervened(s, a)
                    self.assertEqual(
                        s_orig, s_inter,
                        f"Untouched primitive {a} altered at state {s}: T={s_orig} != T'={s_inter}"
                    )

    def test_boundary_clamping(self):
        """Verify clamping semantics on boundaries."""
        # Top boundary clamping
        self.assertEqual(step_original((0, 5), 'U'), (0, 5))
        self.assertEqual(step_intervened((0, 5), 'U'), (0, 5))
        # Bottom boundary clamping
        self.assertEqual(step_original((9, 5), 'D'), (9, 5))
        self.assertEqual(step_intervened((9, 5), 'D'), (9, 5))
        # Left boundary clamping
        self.assertEqual(step_original((5, 0), 'L'), (5, 0))
        self.assertEqual(step_intervened((5, 0), 'L'), (5, 0))
        # Right boundary clamping in T
        self.assertEqual(step_original((5, 9), 'R'), (5, 9))
        # In T', R moves left, so at (5, 9) it goes to (5, 8)
        self.assertEqual(step_intervened((5, 9), 'R'), (5, 8))
        # In T', at (5, 0), R moves left and clamps at (5, 0)
        self.assertEqual(step_intervened((5, 0), 'R'), (5, 0))


if __name__ == '__main__':
    unittest.main()
