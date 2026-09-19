"""
Evaluation metrics for L2T / NEO:
1. Self-Explainability
2. Transferability
3. Action Primitiveness (Appendix C.2.2)
4. Code-Primitive Alignment Matrix (Appendix C.2.1)
"""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from ..data.gridworld import PRIMITIVES, PRIMITIVE_TO_IDX, get_primitive_eval_dataset
from ..models.neo import NeuralTheorizer


def compute_action_primitiveness(
    model: NeuralTheorizer,
    grid_size: int = 10,
    device: str = "cpu",
    boundary: str = "clamp"
) -> float:
    """
    Computes Action Primitiveness score (Appendix C.2.2):
    Measures coverage of the learned action space over ground-truth primitives.
    Score in [0.0, 1.0].
    """
    model.eval()
    dataset = get_primitive_eval_dataset(grid_size=grid_size, boundary=boundary)
    total_pairs = len(dataset)
    if total_pairs == 0:
        return 0.0

    num_codes = model.num_primitives
    covered_count = 0

    with torch.no_grad():
        for item in dataset:
            x = item['x'].unsqueeze(0).to(device)  # (1, 1, 10, 10)
            y = item['y'].unsqueeze(0).to(device)
            gt_pos = (torch.argmax(y).item() // grid_size, torch.argmax(y).item() % grid_size)

            s_x = model.encode(x)
            found_action = False

            # Test every code in codebook
            for c_idx in range(num_codes):
                code_tensor = torch.tensor([c_idx], device=device)
                z = model.codebook.get_embedding(code_tensor)
                s_next = model.executor(s_x, z)
                y_hat = model.decode(s_next)
                pred_pos = (torch.argmax(y_hat).item() // grid_size, torch.argmax(y_hat).item() % grid_size)

                if pred_pos == gt_pos:
                    found_action = True
                    break

            if found_action:
                covered_count += 1

    return float(covered_count) / float(total_pairs)


def compute_code_primitive_alignment(
    model: NeuralTheorizer,
    grid_size: int = 10,
    device: str = "cpu",
    boundary: str = "clamp"
) -> np.ndarray:
    """
    Computes Code-Primitive Alignment Matrix C in R^{|Z| x |A|} (Appendix C.2.1).
    Rows: learned codes z_i
    Columns: oracle primitives [U, R, D, L]
    """
    model.eval()
    dataset = get_primitive_eval_dataset(grid_size=grid_size, boundary=boundary)
    num_codes = model.num_primitives
    num_gt = len(PRIMITIVES)

    alignment_matrix = np.zeros((num_codes, num_gt), dtype=np.int32)

    with torch.no_grad():
        for item in dataset:
            x = item['x'].unsqueeze(0).to(device)
            y = item['y'].unsqueeze(0).to(device)
            gt_prim_idx = item['prim_idx']
            gt_pos = (torch.argmax(y).item() // grid_size, torch.argmax(y).item() % grid_size)

            s_x = model.encode(x)

            for c_idx in range(num_codes):
                code_tensor = torch.tensor([c_idx], device=device)
                z = model.codebook.get_embedding(code_tensor)
                s_next = model.executor(s_x, z)
                y_hat = model.decode(s_next)
                pred_pos = (torch.argmax(y_hat).item() // grid_size, torch.argmax(y_hat).item() % grid_size)

                if pred_pos == gt_pos:
                    alignment_matrix[c_idx, gt_prim_idx] += 1

    return alignment_matrix
