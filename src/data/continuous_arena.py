"""
16x16 Continuous Gaussian-Blob Visual Arena Domain.

Extends spatial evaluation beyond 10x10 one-hot GridWorld along three dimensions:
  1. Larger 16x16 state space (256 base coordinates, ~960 single-step cardinal transitions).
  2. Continuous visual observations: normalized 2D Gaussian blobs (sigma=0.65) with continuous
     sub-pixel starting-position jitter delta ~ Uniform(-0.20, +0.20), breaking finite one-hot memorization.
  3. Contiguous 6x6 central quadrant holdout ([5..10] x [5..10], 36 unseen cells vs. 220 training cells),
     testing out-of-distribution spatial interpolation rather than scattered single-cell holes.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .gridworld import (
    PRIMITIVE_TO_IDX,
    PRIMITIVES,
    SPLIT_PROGRAMS,
    execute_primitive,
    execute_program,
    generate_length_ood_programs,
    is_valid_trajectory,
)

ARENA_SIZE = 16


def get_arena_quadrant_partition(
    grid_size: int = ARENA_SIZE,
    q_min: int = 5,
    q_max: int = 10,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Hold out contiguous central [q_min..q_max]^2 block (6x6 = 36 cells at default 16x16)."""
    val_cells = [(r, c) for r in range(q_min, q_max + 1) for c in range(q_min, q_max + 1)]
    val_set = set(val_cells)
    train_cells = [(r, c) for r in range(grid_size) for c in range(grid_size) if (r, c) not in val_set]
    return train_cells, val_cells


def blob_to_tensor(
    r: int,
    c: int,
    grid_size: int = ARENA_SIZE,
    sigma: float = 0.65,
    jitter_r: float = 0.0,
    jitter_c: float = 0.0,
) -> torch.Tensor:
    """Render continuous 2D Gaussian sprite centered at (r + jitter_r, c + jitter_c) into (1, H, W)."""
    rr = torch.arange(grid_size, dtype=torch.float32).view(grid_size, 1)
    cc = torch.arange(grid_size, dtype=torch.float32).view(1, grid_size)
    cr = float(r) + float(jitter_r)
    cc_val = float(c) + float(jitter_c)
    blob = torch.exp(-0.5 * (((rr - cr) ** 2 + (cc - cc_val) ** 2) / (sigma ** 2)))
    blob = blob / blob.sum().clamp_min(1e-8)
    return blob.unsqueeze(0)


class ContinuousArenaDataset(Dataset):
    """Dataset of continuous Gaussian-blob transitions or OTIB support-query pairs on 16x16 arena."""

    def __init__(
        self,
        programs: List[str],
        num_samples: int,
        grid_size: int = ARENA_SIZE,
        is_evaluation: bool = False,
        jitter_amp: float = 0.20,
        sigma: float = 0.65,
        seed: Optional[int] = None,
    ):
        self.data: List[Dict[str, object]] = []
        rng = random.Random(seed) if seed is not None else random.Random(0)
        valid_by_prog = {
            p: [
                (r, c)
                for r in range(grid_size)
                for c in range(grid_size)
                if is_valid_trajectory(r, c, p, grid_size=grid_size, boundary="clamp")
            ]
            for p in programs
        }

        for _ in range(num_samples):
            prog = rng.choice(programs)
            starts = valid_by_prog[prog]
            if is_evaluation:
                r_s, c_s = rng.choice(starts)
                others = [pt for pt in starts if pt != (r_s, c_s)]
                r_q, c_q = rng.choice(others) if others else (r_s, c_s)
                r_sy, c_sy = execute_program(r_s, c_s, prog, grid_size=grid_size, boundary="clamp")
                r_qy, c_qy = execute_program(r_q, c_q, prog, grid_size=grid_size, boundary="clamp")
                self.data.append({
                    "xs": blob_to_tensor(r_s, c_s, grid_size, sigma, rng.uniform(-jitter_amp, jitter_amp), rng.uniform(-jitter_amp, jitter_amp)),
                    "ys": blob_to_tensor(r_sy, c_sy, grid_size, sigma, 0.0, 0.0),
                    "xq": blob_to_tensor(r_q, c_q, grid_size, sigma, rng.uniform(-jitter_amp, jitter_amp), rng.uniform(-jitter_amp, jitter_amp)),
                    "yq": blob_to_tensor(r_qy, c_qy, grid_size, sigma, 0.0, 0.0),
                    "program": prog,
                })
            else:
                r0, c0 = rng.choice(starts)
                r1, c1 = execute_program(r0, c0, prog, grid_size=grid_size, boundary="clamp")
                self.data.append({
                    "x": blob_to_tensor(r0, c0, grid_size, sigma, rng.uniform(-jitter_amp, jitter_amp), rng.uniform(-jitter_amp, jitter_amp)),
                    "y": blob_to_tensor(r1, c1, grid_size, sigma, 0.0, 0.0),
                    "program": prog,
                })

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.data[idx]


def get_arena_primitive_eval_dataset(
    grid_size: int = ARENA_SIZE,
    sigma: float = 0.65,
) -> List[Dict[str, object]]:
    dataset = []
    for g in PRIMITIVES:
        for r in range(grid_size):
            for c in range(grid_size):
                if is_valid_trajectory(r, c, g, grid_size=grid_size, boundary="clamp"):
                    nr, nc = execute_primitive(r, c, g, grid_size=grid_size, boundary="clamp")
                    dataset.append({
                        "x": blob_to_tensor(r, c, grid_size, sigma=sigma),
                        "y": blob_to_tensor(nr, nc, grid_size, sigma=sigma),
                        "primitive": g,
                        "prim_idx": PRIMITIVE_TO_IDX[g],
                    })
    return dataset


__all__ = [
    "ARENA_SIZE",
    "ContinuousArenaDataset",
    "PRIMITIVES",
    "PRIMITIVE_TO_IDX",
    "SPLIT_PROGRAMS",
    "blob_to_tensor",
    "execute_primitive",
    "generate_length_ood_programs",
    "get_arena_primitive_eval_dataset",
    "get_arena_quadrant_partition",
]
