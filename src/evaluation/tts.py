"""
Algorithm 3: Test-Time Scaling with NEO (select@B) / NEO-S.
Samples B candidate programs with temperature scaling, filters by support validity,
and selects the most frequent consistent theory by majority voting.
"""

from typing import Tuple, List, Dict
from collections import Counter
import torch
import torch.nn.functional as F

from ..models.neo import NeuralTheorizer


def select_at_b_tts(
    model: NeuralTheorizer,
    xs: torch.Tensor,
    ys: torch.Tensor,
    xq: torch.Tensor,
    yq: torch.Tensor,
    B: int = 64,
    temperature: float = 1.0,
    K: int = 4,
    grid_size: int = 10
) -> Tuple[bool, bool, Tuple[int, ...]]:
    """
    Evaluates a single instance (xs, ys, xq, yq) using Algorithm 3 (select@B).
    Vectorizes B candidate rollouts into a single batch for 60x faster test-time search.
    Returns:
        self_correct: bool
        transf_correct: bool
        selected_program: tuple of primitive indices
    """
    model.eval()
    device = xs.device
    gt_s_idx = torch.argmax(ys.view(-1)).item()
    gt_q_idx = torch.argmax(yq.view(-1)).item()

    with torch.no_grad():
        s_1 = model.encode(xs)      # (1, state_dim)
        s_y = model.encode(ys)      # (1, state_dim)

        # Vectorize B candidate rollouts
        curr_s = s_1.repeat(B, 1)   # (B, state_dim)
        target_s = s_y.repeat(B, 1) # (B, state_dim)

        sampled_indices = []        # list of K tensors, each (B,)
        sampled_states = []         # list of K tensors, each (B, state_dim)

        for k in range(K):
            logits = model.programmer(curr_s, target_s)
            z, idx = model.codebook.sample_from_logits(logits, temperature=temperature)
            next_s = model.executor(curr_s, z)
            sampled_indices.append(idx)
            sampled_states.append(next_s)
            curr_s = next_s

        stacked_indices = torch.stack(sampled_indices, dim=0)  # (K, B)

        # Step-wise reconstruction and MDL evaluation
        all_recs = []
        losses = []
        for step_idx, s in enumerate(sampled_states, start=1):
            rec = model.decode(s)  # (B, 1, 10, 10)
            all_recs.append(rec)
            flat_rec = rec.view(B, -1)
            prob_target = flat_rec[:, gt_s_idx]
            nll = -torch.log(prob_target + 1e-7)
            penalized = (model.lambda_mdl ** step_idx) * nll
            losses.append(penalized)

        stacked_losses = torch.stack(losses, dim=0)  # (K, B)
        best_ks = torch.argmin(stacked_losses, dim=0)  # (B,) in 0..K-1

        valid_programs = []
        all_programs = []

        for b in range(B):
            k_star = int(best_ks[b].item()) + 1  # 1..K steps
            prog = tuple(int(stacked_indices[step, b].item()) for step in range(k_star))
            all_programs.append(prog)

            rec_star = all_recs[k_star - 1][b]
            pred_s_pos = torch.argmax(rec_star.view(-1)).item()
            if pred_s_pos == gt_s_idx:
                valid_programs.append(prog)

        # Algorithm 3, Phase 2: Filter and select
        if valid_programs:
            counts = Counter(valid_programs)
            selected_prog, _ = counts.most_common(1)[0]
            self_correct = True
        else:
            counts = Counter(all_programs)
            selected_prog, _ = counts.most_common(1)[0]
            self_correct = False

        # Algorithm 3, Phase 3: Transfer to query xq
        s_curr = model.encode(xq)
        for idx in selected_prog:
            code_t = torch.tensor([idx], device=device)
            z = model.codebook.get_embedding(code_t)
            s_curr = model.executor(s_curr, z)

        y_hat_q = model.decode(s_curr)
        pred_q_pos = torch.argmax(y_hat_q.view(-1)).item()
        transf_correct = (pred_q_pos == gt_q_idx)

    return self_correct, transf_correct, selected_prog

