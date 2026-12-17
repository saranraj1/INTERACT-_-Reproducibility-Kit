"""
Dataset Generator Module for INTERACT-2.
Enforces strict spatial train/test disjointness, adaptation budget sampling,
regression bank generation, and negative control suite creation.
"""

from typing import List, Dict, Tuple, Optional, Any
import random

from src.data.gridworld import DELTAS, GRID_SIZE


def execute_ground_truth(
    r: int,
    c: int,
    action: str,
    scenario: str = "scenario1_aliased",
    grid_size: int = GRID_SIZE,
    boundary: str = "clamp"
) -> Tuple[int, int]:
    """
    Execute true environment transition under Condition T (stationary) or Condition T' (intervened).
    Scenarios:
      - 'baseline_stationary': Standard dynamics (R: 0, +1)
      - 'scenario1_aliased': Directional inversion (R: 0, -1)
      - 'scenario2_diagonal': Diagonal out-of-vocabulary (R: +1, +1)
    """
    if scenario == 'baseline_stationary' or action != 'R':
        dr, dc = DELTAS[action]
    elif scenario == 'scenario1_aliased':
        # R moves left (0, -1)
        dr, dc = (0, -1)
    elif scenario in ('scenario2_diagonal', 'scenario2_oov'):
        # R moves down-right (+1, +1)
        dr, dc = (1, 1)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    if boundary == 'clamp':
        nr = max(0, min(grid_size - 1, r + dr))
        nc = max(0, min(grid_size - 1, c + dc))
    elif boundary == 'wrap':
        nr = (r + dr) % grid_size
        nc = (c + dc) % grid_size
    else:
        raise ValueError(f"Unknown boundary: {boundary}")

    return nr, nc


class PartitionedGridWorldDataset:
    """
    Guarantees strict disjointness between adaptation states and evaluation states.
    S_adapt = { (r, c) | r < 5 } (Top Half, 50 states)
    S_test  = { (r, c) | r >= 5 } (Bottom Half, 50 states)
    """

    def __init__(self, seed: int = 42, grid_size: int = GRID_SIZE):
        self.seed = seed
        self.grid_size = grid_size
        self.rng = random.Random(seed)

        half_r = grid_size // 2
        self.s_adapt_all = [(r, c) for r in range(half_r) for c in range(grid_size)]
        self.s_test_all = [(r, c) for r in range(half_r, grid_size) for c in range(grid_size)]

        # Verify disjointness invariant at initialization
        assert set(self.s_adapt_all).isdisjoint(set(self.s_test_all)), \
            "CRITICAL ERROR: S_adapt and S_test overlap!"

    def get_adaptation_transitions(
        self,
        action: str,
        n_adapt: int,
        scenario: str = "scenario1_aliased"
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """
        Sample n_adapt transition pairs strictly from S_adapt.
        """
        chosen_starts = self.rng.sample(self.s_adapt_all, min(n_adapt, len(self.s_adapt_all)))
        pairs = []
        for r, c in chosen_starts:
            nr, nc = execute_ground_truth(r, c, action, scenario=scenario)
            pairs.append(((r, c), (nr, nc)))
        return pairs

    def get_heldout_test_transitions(
        self,
        action: str,
        n_test: int = 100,
        scenario: str = "scenario1_aliased"
    ) -> List[Dict[str, Any]]:
        """
        Generate n_test single-step evaluation transitions strictly from S_test.
        """
        transitions = []
        # Cycle through S_test deterministically
        for i in range(n_test):
            r, c = self.s_test_all[i % len(self.s_test_all)]
            nr, nc = execute_ground_truth(r, c, action, scenario=scenario)
            transitions.append({
                'start_pos': [r, c],
                'action': action,
                'target_pos': [nr, nc]
            })
        return transitions

    def generate_stationary_validation_set(
        self,
        n_trajectories: int = 600,
        program_length_range: Tuple[int, int] = (2, 5)
    ) -> List[Dict[str, Any]]:
        """
        Generate N=600 stationary validation trajectories strictly under Condition T.
        Used solely for CUSUM threshold calibration (tau_detect = Q_0.999).
        """
        rng = random.Random(self.seed + 9999)
        from src.data.gridworld import PRIMITIVES
        trajectories = []
        for _ in range(n_trajectories):
            length = rng.randint(program_length_range[0], program_length_range[1])
            prog = "".join(rng.choice(PRIMITIVES) for _ in range(length))
            r = rng.randint(0, 9)
            c = rng.randint(0, 9)
            states = [[r, c]]
            curr_r, curr_c = r, c
            for act in prog:
                curr_r, curr_c = execute_ground_truth(curr_r, curr_c, act, scenario='baseline_stationary')
                states.append([curr_r, curr_c])
            trajectories.append({
                'program': prog,
                'states': states
            })
        return trajectories

    def generate_rollout_stability_programs(
        self,
        n_programs: int = 50,
        program_length_range: Tuple[int, int] = (3, 6),
        affected_action: str = 'R'
    ) -> List[Dict[str, Any]]:
        """
        Generate N=50 mixed-composition programs for Test 3 (Rollout Stability).
        Contains pre-intervention steps using untouched primitives followed by affected action.
        """
        rng = random.Random(self.seed + 8888)
        from src.data.gridworld import PRIMITIVES
        programs = []
        untouched = [p for p in PRIMITIVES if p != affected_action]
        min_len = max(2, program_length_range[0])
        max_len = max(min_len, program_length_range[1])
        for _ in range(n_programs):
            total_len = rng.randint(min_len, max_len)
            pre_len = rng.randint(1, total_len - 1)
            post_len = total_len - pre_len
            pre_prog = "".join(rng.choice(untouched) for _ in range(pre_len))
            post_prog = affected_action + "".join(rng.choice(PRIMITIVES) for _ in range(post_len - 1))
            prog = pre_prog + post_prog

            r, c = rng.choice(self.s_test_all)
            states = [[r, c]]
            curr_r, curr_c = r, c
            for act in prog:
                curr_r, curr_c = execute_ground_truth(
                    curr_r, curr_c, act, scenario='baseline_stationary', grid_size=self.grid_size
                )
                states.append([curr_r, curr_c])

            programs.append({
                'program': prog,
                'states': states,
                'first_affected_timestep': pre_len
            })
        return programs


def generate_regression_bank(
    seed_or_dataset: Any = 42,
    total_samples: int = 200,
    untouched_actions: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Generate protected regression bank:
    Exactly 200 transitions on untouched primitives {U, D, L}.
    Stratified: 100 Interior, 100 Boundary. Balanced across U, D, L.
    """
    if isinstance(seed_or_dataset, PartitionedGridWorldDataset):
        seed = seed_or_dataset.seed
    else:
        seed = int(seed_or_dataset)

    if untouched_actions is None:
        untouched_actions = ['U', 'D', 'L']

    rng = random.Random(seed)
    interior_states = [(r, c) for r in range(1, 9) for c in range(1, 9)]  # 64 states
    boundary_states = [
        (r, c) for r in range(10) for c in range(10)
        if r in (0, 9) or c in (0, 9)
    ]  # 36 states

    target_per_action_interior = (total_samples // 2) // len(untouched_actions)
    target_per_action_boundary = (total_samples // 2) // len(untouched_actions)

    bank = []

    # 1. Interior transitions
    for act in untouched_actions:
        sampled_interior = [rng.choice(interior_states) for _ in range(target_per_action_interior)]
        for r, c in sampled_interior:
            nr, nc = execute_ground_truth(r, c, act, scenario='baseline_stationary')
            bank.append({
                'start_pos': [r, c],
                'action': act,
                'target_pos': [nr, nc],
                'region': 'interior'
            })

    # 2. Boundary transitions
    for act in untouched_actions:
        sampled_boundary = [rng.choice(boundary_states) for _ in range(target_per_action_boundary)]
        for r, c in sampled_boundary:
            nr, nc = execute_ground_truth(r, c, act, scenario='baseline_stationary')
            bank.append({
                'start_pos': [r, c],
                'action': act,
                'target_pos': [nr, nc],
                'region': 'boundary'
            })

    # Fill any remainder deterministically balancing interior vs boundary to hit 50/50 split
    target_half = total_samples // 2
    n_interior = sum(1 for item in bank if item['region'] == 'interior')
    n_boundary = sum(1 for item in bank if item['region'] == 'boundary')
    while n_interior < target_half:
        act = rng.choice(untouched_actions)
        r, c = rng.choice(interior_states)
        nr, nc = execute_ground_truth(r, c, act, scenario='baseline_stationary')
        bank.append({
            'start_pos': [r, c], 'action': act, 'target_pos': [nr, nc], 'region': 'interior'
        })
        n_interior += 1
    while n_boundary < (total_samples - target_half):
        act = rng.choice(untouched_actions)
        r, c = rng.choice(boundary_states)
        nr, nc = execute_ground_truth(r, c, act, scenario='baseline_stationary')
        bank.append({
            'start_pos': [r, c], 'action': act, 'target_pos': [nr, nc], 'region': 'boundary'
        })
        n_boundary += 1

    return bank


def generate_adaptation_set(
    dataset_or_seed: Any,
    action: str = 'R',
    n_adapt: int = 10,
    scenario: str = "scenario1_aliased",
    **kwargs
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Helper to generate adaptation set using PartitionedGridWorldDataset."""
    if isinstance(dataset_or_seed, PartitionedGridWorldDataset):
        dataset = dataset_or_seed
    else:
        dataset = PartitionedGridWorldDataset(seed=int(dataset_or_seed))
    n_samples = kwargs.get('n_samples', n_adapt)
    return dataset.get_adaptation_transitions(action=action, n_adapt=n_samples, scenario=scenario)


def generate_heldout_test_set(
    dataset_or_seed: Any,
    action: str = 'R',
    n_test: int = 100,
    scenario: str = "scenario1_aliased",
    **kwargs
) -> List[Dict[str, Any]]:
    """Helper to generate held-out test set using PartitionedGridWorldDataset."""
    if isinstance(dataset_or_seed, PartitionedGridWorldDataset):
        dataset = dataset_or_seed
    else:
        dataset = PartitionedGridWorldDataset(seed=int(dataset_or_seed))
    n_samples = kwargs.get('n_samples', n_test)
    return dataset.get_heldout_test_transitions(action=action, n_test=n_samples, scenario=scenario)


def generate_negative_controls(dataset_or_seed: Any = 42) -> Dict[str, Any]:
    """
    Generate structured datasets and observation traces for all 4 mandatory negative controls:
    1. Inertia: Unchanged environment T.
    2. Specificity: Wrong-token injected.
    3. Irrelevant Evidence: Only U, D, L.
    4. Starvation: N=1 transition.
    """
    if isinstance(dataset_or_seed, PartitionedGridWorldDataset):
        dataset = dataset_or_seed
    else:
        dataset = PartitionedGridWorldDataset(seed=int(dataset_or_seed))

    # 1. Inertia
    inertia_adapt = dataset.get_adaptation_transitions(action='R', n_adapt=10, scenario='baseline_stationary')
    inertia_traces = [
        {'program': 'R', 'states': [list(t[0]), list(t[1])]} for t in inertia_adapt
    ] + [
        {'program': 'U', 'states': [[r, c], [max(0, r - 1), c]]} for (r, c) in dataset.s_adapt_all[:5]
    ]

    # 2. Specificity: wrong target (9, 9)
    spec_adapt = [((r, c), (9, 9)) for (r, c), _ in dataset.get_adaptation_transitions(action='R', n_adapt=10, scenario='scenario1_aliased')]
    spec_traces = [
        {'program': 'R', 'states': [[r, c], [9, 9]]} for (r, c), _ in spec_adapt
    ] + [
        {'program': 'U', 'states': [[r, c], [max(0, r - 1), c]]} for (r, c) in dataset.s_adapt_all[:5]
    ]

    # 3. Irrelevant Evidence: Only untouched primitives U, D, L
    irrel_adapt = []
    irrel_traces = []
    for act in ['U', 'D', 'L']:
        act_pairs = dataset.get_adaptation_transitions(action=act, n_adapt=5, scenario='baseline_stationary')
        irrel_adapt.extend(act_pairs)
        irrel_traces.extend([{'program': act, 'states': [list(t[0]), list(t[1])]} for t in act_pairs])

    # 4. Starvation: N=1 transition
    starv_adapt = dataset.get_adaptation_transitions(action='R', n_adapt=1, scenario='scenario1_aliased')
    starv_traces = [{'program': 'R', 'states': [list(starv_adapt[0][0]), list(starv_adapt[0][1])]}]

    return {
        'inertia': {'traces': inertia_traces, 'adaptation_data': inertia_adapt},
        'specificity': {'traces': spec_traces, 'adaptation_data': spec_adapt},
        'irrelevant_evidence': {'traces': irrel_traces, 'adaptation_data': irrel_adapt},
        'starvation': {'traces': starv_traces, 'adaptation_data': starv_adapt},
        'inertia_data': inertia_adapt,
        'irrelevant_data': irrel_adapt,
        'starvation_data': starv_adapt
    }
