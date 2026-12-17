"""
GridWorld Environment and OTIB-GridWorld Benchmark Split Generator.
Faithfully implements Section 5.1, Section 5.3, and Appendix C.3 from Baek et al. (ICML 2026).
"""

import random
from typing import List, Tuple, Dict, Optional
import torch
from torch.utils.data import Dataset

GRID_SIZE = 10

# Ground-truth motion primitives (Table 6)
PRIMITIVES = ['U', 'R', 'D', 'L']
PRIMITIVE_NAMES = {
    'U': 'move_up',
    'R': 'move_right',
    'D': 'move_down',
    'L': 'move_left'
}
PRIMITIVE_TO_IDX = {'U': 0, 'R': 1, 'D': 2, 'L': 3}

DELTAS = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1)
}

# Anchor programs present in training for all alpha (Appendix C.3)
ANCHORS = ['UUU', 'DDD', 'LLL', 'RRR']

# Exact short program splits defined in Appendix C.3
SPLIT_PROGRAMS = {
    0.33: {
        'train': ANCHORS + ['U', 'LU', 'DL', 'DR', 'DD', 'DDL', 'DRR'],
        'comp_ood': ['L', 'R', 'D', 'LL', 'RR', 'UU', 'RU', 'RRL', 'LLU', 'DLL', 'RUU', 'DDR', 'RRU']
    },
    0.66: {
        'train': ANCHORS + ['U', 'D', 'R', 'LU', 'DL', 'DR', 'UU', 'DD', 'RR', 'LUU', 'LLU', 'DRR', 'DDR', 'RRU'],
        'comp_ood': ['L', 'LL', 'DLL', 'RU', 'RUU']
    },
    1.00: {
        'train': ANCHORS + [
            'U', 'D', 'R', 'L',
            'UU', 'DD', 'LL', 'RR', 'LU', 'DL', 'DR', 'RU', 'UL', 'UR', 'LD', 'RD',
            'LUU', 'LLU', 'DRR', 'DDR', 'RRU', 'RRL', 'DLL', 'RUU', 'UDD', 'DUU', 'LRR', 'RLL'
        ],
        'comp_ood': []
    }
}


def pos_to_tensor(r: int, c: int, grid_size: int = GRID_SIZE) -> torch.Tensor:
    """Convert (row, col) coordinates to a 1xHxW one-hot tensor."""
    t = torch.zeros(1, grid_size, grid_size, dtype=torch.float32)
    t[0, r, c] = 1.0
    return t


def tensor_to_pos(t: torch.Tensor) -> Tuple[int, int]:
    """Convert a 1xHxW or HxW tensor to (row, col) coordinates via argmax."""
    if t.dim() == 3:
        t = t.squeeze(0)
    flat_idx = int(torch.argmax(t))
    r = flat_idx // t.shape[1]
    c = flat_idx % t.shape[1]
    return r, c


def execute_primitive(r: int, c: int, prim: str, grid_size: int = GRID_SIZE, boundary: str = 'clamp') -> Tuple[int, int]:
    """Execute a single atomic motion primitive with boundary clipping or toroidal wrapping."""
    dr, dc = DELTAS[prim]
    if boundary == 'clamp':
        nr = max(0, min(grid_size - 1, r + dr))
        nc = max(0, min(grid_size - 1, c + dc))
    elif boundary == 'wrap':
        nr = (r + dr) % grid_size
        nc = (c + dc) % grid_size
    else:
        raise ValueError(f"Unknown boundary mode: {boundary}")
    return nr, nc


def execute_program(r: int, c: int, program: str, grid_size: int = GRID_SIZE, boundary: str = 'clamp') -> Tuple[int, int]:
    """Execute a sequence of primitives starting from (r, c)."""
    curr_r, curr_c = r, c
    for p in program:
        curr_r, curr_c = execute_primitive(curr_r, curr_c, p, grid_size, boundary=boundary)
    return curr_r, curr_c


def is_valid_trajectory(r: int, c: int, program: str, grid_size: int = GRID_SIZE, boundary: str = 'clamp') -> bool:
    """Check if the program can be executed without hitting boundaries (only relevant for clamp)."""
    if boundary == 'wrap':
        return True
    curr_r, curr_c = r, c
    for p in program:
        dr, dc = DELTAS[p]
        curr_r += dr
        curr_c += dc
        if not (0 <= curr_r < grid_size and 0 <= curr_c < grid_size):
            return False
    return True


def sample_valid_start_pos(
    program: str,
    grid_size: int = GRID_SIZE,
    boundary: str = 'clamp',
    rng: Optional[random.Random] = None,
) -> Tuple[int, int]:
    """Sample an initial position (r, c) such that the program stays on the grid."""
    r_gen = rng if rng is not None else random
    if boundary == 'wrap':
        return r_gen.randint(0, grid_size - 1), r_gen.randint(0, grid_size - 1)

    valid_starts = [
        (r, c)
        for r in range(grid_size)
        for c in range(grid_size)
        if is_valid_trajectory(r, c, program, grid_size, boundary=boundary)
    ]
    if not valid_starts:
        return r_gen.randint(0, grid_size - 1), r_gen.randint(0, grid_size - 1)
    return r_gen.choice(valid_starts)


def sample_support_query_pair(
    program: str,
    grid_size: int = GRID_SIZE,
    boundary: str = 'clamp',
    rng: Optional[random.Random] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate a support-query pair (xs, ys, xq, yq) sharing the same latent program.
    xs, xq have distinct initial positions if possible.
    """
    r_gen = rng if rng is not None else random
    # Support pair
    r_s, c_s = sample_valid_start_pos(program, grid_size, boundary=boundary, rng=r_gen)
    r_sy, c_sy = execute_program(r_s, c_s, program, grid_size, boundary=boundary)
    xs = pos_to_tensor(r_s, c_s, grid_size)
    ys = pos_to_tensor(r_sy, c_sy, grid_size)

    # Query pair (distinct starting position)
    if boundary == 'wrap':
        valid_starts = [
            (r, c)
            for r in range(grid_size)
            for c in range(grid_size)
            if (r, c) != (r_s, c_s)
        ]
    else:
        valid_starts = [
            (r, c)
            for r in range(grid_size)
            for c in range(grid_size)
            if is_valid_trajectory(r, c, program, grid_size, boundary=boundary) and (r, c) != (r_s, c_s)
        ]

    if valid_starts:
        r_q, c_q = r_gen.choice(valid_starts)
    else:
        r_q, c_q = sample_valid_start_pos(program, grid_size, boundary=boundary, rng=r_gen)

    r_qy, c_qy = execute_program(r_q, c_q, program, grid_size, boundary=boundary)
    xq = pos_to_tensor(r_q, c_q, grid_size)
    yq = pos_to_tensor(r_qy, c_qy, grid_size)

    return xs, ys, xq, yq


class GridWorldDataset(Dataset):
    """
    Dataset of (x, y) transition pairs or (xs, ys, xq, yq) support-query pairs.
    """
    def __init__(
        self,
        programs: List[str],
        num_samples: int,
        grid_size: int = GRID_SIZE,
        is_evaluation: bool = False,
        boundary: str = 'clamp',
        seed: Optional[int] = None,
        rng: Optional[random.Random] = None,
    ):
        self.programs = programs
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.is_evaluation = is_evaluation
        self.boundary = boundary
        self._rng = rng if rng is not None else (random.Random(seed) if seed is not None else None)
        self.data = []
        self._generate()

    def _generate(self):
        r_gen = self._rng if self._rng is not None else random
        for _ in range(self.num_samples):
            prog = r_gen.choice(self.programs)
            if self.is_evaluation:
                xs, ys, xq, yq = sample_support_query_pair(prog, self.grid_size, boundary=self.boundary, rng=r_gen)
                self.data.append({
                    'xs': xs, 'ys': ys,
                    'xq': xq, 'yq': yq,
                    'program': prog,
                    'length': len(prog)
                })
            else:
                r, c = sample_valid_start_pos(prog, self.grid_size, boundary=self.boundary, rng=r_gen)
                r_y, c_y = execute_program(r, c, prog, self.grid_size, boundary=self.boundary)
                x = pos_to_tensor(r, c, self.grid_size)
                y = pos_to_tensor(r_y, c_y, self.grid_size)
                self.data.append({
                    'x': x, 'y': y,
                    'program': prog,
                    'length': len(prog)
                })

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.data[idx]


def generate_length_ood_programs(
    num_programs: int = 100,
    min_len: int = 4,
    max_len: int = 8,
    seed: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> List[str]:
    """Generate programs of length 4-8 steps for length OOD evaluation."""
    r_gen = rng if rng is not None else (random.Random(seed) if seed is not None else random)
    progs = []
    for _ in range(num_programs):
        length = r_gen.randint(min_len, max_len)
        prog = ''.join(r_gen.choices(PRIMITIVES, k=length))
        progs.append(prog)
    return progs


def get_primitive_eval_dataset(grid_size: int = GRID_SIZE, boundary: str = 'clamp') -> List[Dict[str, torch.Tensor]]:
    """
    Construct the Action Primitiveness dataset D_prim (Appendix C.2.2).
    Each ground truth primitive g in G is applied to all valid starting states.
    """
    dataset = []
    for g in PRIMITIVES:
        for r in range(grid_size):
            for c in range(grid_size):
                if is_valid_trajectory(r, c, g, grid_size, boundary=boundary):
                    r_y, c_y = execute_primitive(r, c, g, grid_size, boundary=boundary)
                    x = pos_to_tensor(r, c, grid_size)
                    y = pos_to_tensor(r_y, c_y, grid_size)
                    dataset.append({
                        'x': x,
                        'y': y,
                        'primitive': g,
                        'prim_idx': PRIMITIVE_TO_IDX[g]
                    })
    return dataset
