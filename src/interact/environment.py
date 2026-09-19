"""
INTERACT-1A Transition Dynamics & GridWorld Environment.
Implements original dynamics T and intervened dynamics T' (directional inversion of move_right).
Strictly adheres to Section 4 of INTERACT1_IMPLEMENTATION_PLAN.md.
"""

from typing import Tuple, List, Dict

GRID_SIZE = 10

# Original displacement vectors
ORIGINAL_DELTAS: Dict[str, Tuple[int, int]] = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1),
}

# Intervened displacement vectors (directional inversion of R: (0, 1) -> (0, -1))
INTERVENED_DELTAS: Dict[str, Tuple[int, int]] = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, -1),
}

PRIMITIVE_NAMES: Dict[str, str] = {
    'U': 'move_up',
    'D': 'move_down',
    'L': 'move_left',
    'R': 'move_right',
}

NAME_TO_CHAR: Dict[str, str] = {v: k for k, v in PRIMITIVE_NAMES.items()}


def clamp(val: int, low: int = 0, high: int = GRID_SIZE - 1) -> int:
    """Clamp coordinate to grid boundaries [low, high]."""
    return max(low, min(high, val))


def step_original(state: Tuple[int, int], action_char: str) -> Tuple[int, int]:
    """
    Original Transition Dynamics T(s, a) = clamp(s + delta(a), 0, 9).
    """
    if action_char not in ORIGINAL_DELTAS:
        raise ValueError(f"Unknown action: {action_char}")
    dr, dc = ORIGINAL_DELTAS[action_char]
    return clamp(state[0] + dr), clamp(state[1] + dc)


def step_intervened(state: Tuple[int, int], action_char: str) -> Tuple[int, int]:
    """
    Intervened Transition Dynamics T'(s, a) = clamp(s + delta'(a), 0, 9).
    where delta'(R) = (0, -1) and delta'(a) = delta(a) for a in {U, D, L}.
    """
    if action_char not in INTERVENED_DELTAS:
        raise ValueError(f"Unknown action: {action_char}")
    dr, dc = INTERVENED_DELTAS[action_char]
    return clamp(state[0] + dr), clamp(state[1] + dc)


def execute_trajectory_original(start_state: Tuple[int, int], program: str) -> List[Tuple[int, int]]:
    """Execute a program under original dynamics T. Returns [s_0, s_1, ..., s_K]."""
    traj = [start_state]
    curr = start_state
    for p in program:
        curr = step_original(curr, p)
        traj.append(curr)
    return traj


def execute_trajectory_intervened(start_state: Tuple[int, int], program: str) -> List[Tuple[int, int]]:
    """Execute a program under intervened dynamics T'. Returns [s'_0, s'_1, ..., s'_K]."""
    traj = [start_state]
    curr = start_state
    for p in program:
        curr = step_intervened(curr, p)
        traj.append(curr)
    return traj
