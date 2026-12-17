"""
OTIB-Arithmetic Dataset & Perceptual Number-Line Domain.

Implements an Observation-Transition-Induction Benchmark over bounded integers n in [0, 99]:
  - 4 primitive algebraic operators (coprime step sizes avoiding AAA == C MDL collapse):
      'A': +1, 'B': -1, 'C': +4, 'D': -4   (clamped to [0, 99])
  - Perceptual representation: 100-bin normalized Gaussian-blurred number-line density
    with optional continuous sub-bin offset jitter (sigma=0.75).
  - Contiguous held-out interpolation band: val_states = [40..59] (20 states),
    train_states = [0..39] + [60..99] (80 states).
  - Compositional OOD program splits matching alpha=0.33 semantics: operators B, C, D never
    appear in isolation during training.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

ARITH_NUM_STATES = 100
ARITH_OPS = ("A", "B", "C", "D")
ARITH_OP_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}
ARITH_DELTAS = {"A": 1, "B": -1, "C": 4, "D": -4}

ARITH_ANCHORS = ["AAA", "BBB", "CCC", "DDD"]
ARITH_SPLIT_PROGRAMS: Dict[str, List[str]] = {
    "train": ARITH_ANCHORS + ["A", "AA", "CA", "DA", "CB", "DC", "DD"],
    "comp_ood": ["B", "C", "D", "BB", "CC", "DB", "CD", "CCA", "CCB", "BBA", "CAA", "DBB", "DDA"],
}


def get_arithmetic_partition(
    num_states: int = ARITH_NUM_STATES,
    holdout_start: int = 40,
    holdout_end: int = 59,
) -> Tuple[List[int], List[int]]:
    """Return disjoint (train_states, val_states) holding out contiguous [holdout_start, holdout_end]."""
    val_states = list(range(holdout_start, holdout_end + 1))
    val_set = set(val_states)
    train_states = [s for s in range(num_states) if s not in val_set]
    return train_states, val_states


def state_to_perceptual_tensor(
    val: int,
    num_states: int = ARITH_NUM_STATES,
    sigma: float = 0.75,
    jitter: float = 0.0,
) -> torch.Tensor:
    """Encode scalar integer state (with optional sub-unit continuous jitter) as 100-bin probability density."""
    grid = torch.arange(num_states, dtype=torch.float32)
    center = float(val) + float(jitter)
    weights = torch.exp(-0.5 * ((grid - center) / sigma) ** 2)
    return weights / weights.sum().clamp_min(1e-8)


def execute_arith_op(n: int, op: str, num_states: int = ARITH_NUM_STATES) -> int:
    next_n = n + ARITH_DELTAS[op]
    return max(0, min(num_states - 1, next_n))


def execute_arith_program(n: int, program: str, num_states: int = ARITH_NUM_STATES) -> int:
    curr = n
    for op in program:
        curr = execute_arith_op(curr, op, num_states=num_states)
    return curr


def is_valid_arith_trajectory(n: int, program: str, num_states: int = ARITH_NUM_STATES) -> bool:
    curr = n
    for op in program:
        curr += ARITH_DELTAS[op]
        if not (0 <= curr < num_states):
            return False
    return True


def generate_arith_length_ood(
    num_programs: int = 20,
    min_len: int = 4,
    max_len: int = 8,
    seed: Optional[int] = None,
) -> List[str]:
    rng = random.Random(seed) if seed is not None else random.Random(0)
    return ["".join(rng.choices(ARITH_OPS, k=rng.randint(min_len, max_len))) for _ in range(num_programs)]


class ArithmeticOTIBDataset(Dataset):
    """Dataset of single-program pairs (x, y) or support-query OTIB pairs (xs, ys, xq, yq)."""

    def __init__(
        self,
        programs: List[str],
        num_samples: int,
        num_states: int = ARITH_NUM_STATES,
        is_evaluation: bool = False,
        jitter_amp: float = 0.20,
        sigma: float = 0.75,
        seed: Optional[int] = None,
    ):
        self.data: List[Dict[str, object]] = []
        rng = random.Random(seed) if seed is not None else random.Random(0)
        valid_by_prog = {
            p: [s for s in range(num_states) if is_valid_arith_trajectory(s, p, num_states=num_states)]
            for p in programs
        }

        for _ in range(num_samples):
            prog = rng.choice(programs)
            starts = valid_by_prog[prog]
            if is_evaluation:
                s0 = rng.choice(starts)
                other = [s for s in starts if s != s0]
                q0 = rng.choice(other) if other else s0
                s1 = execute_arith_program(s0, prog, num_states=num_states)
                q1 = execute_arith_program(q0, prog, num_states=num_states)
                self.data.append({
                    "xs": state_to_perceptual_tensor(s0, num_states, sigma=sigma, jitter=rng.uniform(-jitter_amp, jitter_amp)),
                    "ys": state_to_perceptual_tensor(s1, num_states, sigma=sigma, jitter=0.0),
                    "xq": state_to_perceptual_tensor(q0, num_states, sigma=sigma, jitter=rng.uniform(-jitter_amp, jitter_amp)),
                    "yq": state_to_perceptual_tensor(q1, num_states, sigma=sigma, jitter=0.0),
                    "program": prog,
                })
            else:
                s0 = rng.choice(starts)
                s1 = execute_arith_program(s0, prog, num_states=num_states)
                self.data.append({
                    "x": state_to_perceptual_tensor(s0, num_states, sigma=sigma, jitter=rng.uniform(-jitter_amp, jitter_amp)),
                    "y": state_to_perceptual_tensor(s1, num_states, sigma=sigma, jitter=0.0),
                    "program": prog,
                })

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.data[idx]


def get_arith_primitive_eval_dataset(
    num_states: int = ARITH_NUM_STATES,
    sigma: float = 0.75,
) -> List[Dict[str, object]]:
    dataset = []
    for g in ARITH_OPS:
        for s in range(num_states):
            if is_valid_arith_trajectory(s, g, num_states=num_states):
                ns = execute_arith_op(s, g, num_states=num_states)
                dataset.append({
                    "x": state_to_perceptual_tensor(s, num_states, sigma=sigma, jitter=0.0),
                    "y": state_to_perceptual_tensor(ns, num_states, sigma=sigma, jitter=0.0),
                    "primitive": g,
                    "prim_idx": ARITH_OP_TO_IDX[g],
                })
    return dataset
