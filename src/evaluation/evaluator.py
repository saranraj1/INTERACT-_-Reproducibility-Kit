"""
Benchmark Evaluator running full OTIB evaluation protocol across:
- In-Distribution Test
- Compositional OOD Test
- Length OOD Test
- Action Primitiveness
- Alignment Matrix
"""

from typing import Dict, Any, List
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.neo import NeuralTheorizer
from .metrics import compute_action_primitiveness, compute_code_primitive_alignment
from .tts import select_at_b_tts


def evaluate_model_on_dataset(
    model: NeuralTheorizer,
    dataloader: DataLoader,
    K: int = 4,
    device: str = "cpu",
    use_tts: bool = False,
    tts_budget: int = 64
) -> Dict[str, float]:
    """
    Evaluates self-explainability and transferability on a given dataset split.
    """
    model.eval()
    total = 0
    self_correct_count = 0
    transf_correct_count = 0

    with torch.no_grad():
        for batch in dataloader:
            xs = batch['xs'].to(device)
            ys = batch['ys'].to(device)
            xq = batch['xq'].to(device)
            yq = batch['yq'].to(device)
            B = xs.shape[0]

            if use_tts:
                for b in range(B):
                    s_corr, t_corr, _ = select_at_b_tts(
                        model,
                        xs[b:b+1], ys[b:b+1],
                        xq[b:b+1], yq[b:b+1],
                        B=tts_budget,
                        temperature=1.0,
                        K=K
                    )
                    self_correct_count += int(s_corr)
                    transf_correct_count += int(t_corr)
                    total += 1
            else:
                self_corr, transf_corr, *_ = model.evaluate_transfer_greedy(
                    xs, ys, xq, yq, K=K
                )
                self_correct_count += int(self_corr.sum().item())
                transf_correct_count += int(transf_corr.sum().item())
                total += B

    return {
        'self_explain': float(self_correct_count) / max(1, total),
        'transferability': float(transf_correct_count) / max(1, total),
        'total_evaluated': total
    }


def evaluate_baseline_on_dataset(
    baseline_model: Any,
    dataloader: DataLoader,
    device: str = "cpu",
    optimize_test_time: bool = False
) -> Dict[str, float]:
    """
    Evaluates monolithic baselines (Disc-Mono, Cont-Mono, Cont-Mono-Opt).
    """
    baseline_model.eval()
    total = 0
    self_correct_count = 0
    transf_correct_count = 0

    with torch.no_grad():
        for batch in dataloader:
            xs = batch['xs'].to(device)
            ys = batch['ys'].to(device)
            xq = batch['xq'].to(device)
            yq = batch['yq'].to(device)

            if hasattr(baseline_model, 'encode_action'):  # Cont-Mono / Cont-Mono-Opt
                s_corr, t_corr = baseline_model.evaluate_transfer(
                    xs, ys, xq, yq, optimize_test_time=optimize_test_time
                )
            else:  # Disc-Mono
                s_corr, t_corr = baseline_model.evaluate_transfer(xs, ys, xq, yq)

            self_correct_count += int(s_corr.sum().item())
            transf_correct_count += int(t_corr.sum().item())
            total += xs.shape[0]

    return {
        'self_explain': float(self_correct_count) / max(1, total),
        'transferability': float(transf_correct_count) / max(1, total),
        'total_evaluated': total
    }
