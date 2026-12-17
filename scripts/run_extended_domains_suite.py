"""
Experiment E6: Multi-Domain Generalization Suite Beyond 10x10 GridWorld.

Tests the two-barrier causal thesis across two qualitatively distinct environments using the
unmodified NeuralTheorizer architecture (56,736-param Executor, 55,430-param Programmer, 96-param Codebook):
  1. 16x16 Continuous Gaussian-Blob Visual Arena: visual sprites (sigma=0.65) with continuous
     sub-pixel jitter +-0.20 and contiguous 6x6 central quadrant holdout ([5..10]^2 = 36 cells).
  2. OTIB-Arithmetic: 1D perceptual integers [0..99], non-aliased ops {+1, -1, +4, -4}, contiguous
     band [40..59] holdout, evaluating standard MLP, equiv-reg MLP (dead-zone failure),
     EquivLinear 1D (E6-B), amortized Stage-2 Gumbel-STE, and NEO-S MDL search recovery.

Zero held-out leakage: neither VAE equivariance nor Stage-1 rollouts touch held-out targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.arithmetic import (  # noqa: E402
    ARITH_NUM_STATES,
    ARITH_OP_TO_IDX,
    ARITH_OPS,
    ARITH_SPLIT_PROGRAMS,
    ArithmeticOTIBDataset,
    execute_arith_op,
    generate_arith_length_ood,
    get_arith_primitive_eval_dataset,
    get_arithmetic_partition,
    state_to_perceptual_tensor,
)
from src.data.continuous_arena import (  # noqa: E402
    ARENA_SIZE,
    PRIMITIVES,
    SPLIT_PROGRAMS,
    ContinuousArenaDataset,
    blob_to_tensor,
    execute_primitive,
    generate_length_ood_programs,
    get_arena_primitive_eval_dataset,
    get_arena_quadrant_partition,
)
from src.models.codebook import VectorQuantizer  # noqa: E402
from src.models.domain_vaes import (  # noqa: E402
    ArenaStateVAE,
    ArithmeticStateVAE,
    EquivLinearArithmeticVAE,
)
from src.models.neo import NeuralTheorizer  # noqa: E402
from src.models.networks import ProgramExecutor  # noqa: E402
from src.training.losses import compute_neo_total_loss  # noqa: E402
from src.utils.seeding import set_global_seed  # noqa: E402

SEEDS = [42, 123, 456]
OUT_DIR = REPO_ROOT / "results" / "e6_extended_domains"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARENA_OP_TO_IDX = {"U": 0, "D": 1, "L": 2, "R": 3}


def _measure_val_geometry(
    domain: str,
    vae: nn.Module,
    canonical_x: torch.Tensor,
    target_idx: torch.Tensor,
    val_partition: List[Any],
) -> Dict[str, float]:
    n_states = canonical_x.size(0)
    with torch.no_grad():
        mu_all = vae.encode(canonical_x, deterministic=True)
        det_logits = vae.decode_logits(mu_all).view(n_states, -1)
        recon_acc = 100.0 * float((torch.argmax(det_logits, dim=-1) == target_idx).float().mean().item())

        cosines: List[float] = []
        norms: List[float] = []
        if domain == "arithmetic":
            for op in ARITH_OPS:
                vecs = []
                for s in val_partition:
                    ns = execute_arith_op(s, op)
                    if ns != s:
                        dv = mu_all[ns] - mu_all[s]
                        vecs.append(dv)
                        norms.append(float(torch.norm(dv).item()))
                if len(vecs) >= 2:
                    m = torch.stack(vecs)
                    m_n = m / torch.norm(m, dim=-1, keepdim=True).clamp_min(1e-8)
                    sim = m_n @ m_n.t()
                    cosines.extend(sim[torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)].tolist())
        else:
            for op in PRIMITIVES:
                vecs = []
                for r, c in val_partition:
                    nr, nc = execute_primitive(r, c, op, ARENA_SIZE, boundary="clamp")
                    if (nr, nc) != (r, c):
                        dv = mu_all[nr * ARENA_SIZE + nc] - mu_all[r * ARENA_SIZE + c]
                        vecs.append(dv)
                        norms.append(float(torch.norm(dv).item()))
                if len(vecs) >= 2:
                    m = torch.stack(vecs)
                    m_n = m / torch.norm(m, dim=-1, keepdim=True).clamp_min(1e-8)
                    sim = m_n @ m_n.t()
                    cosines.extend(sim[torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)].tolist())

    return {
        "recon_acc": recon_acc,
        "val_mean_pairwise_cos": float(np.mean(cosines)) if cosines else 0.0,
        "val_norm_cv": float(np.std(norms) / np.mean(norms)) if norms and np.mean(norms) > 0 else 0.0,
    }


def _train_domain_vae(
    domain: str,
    seed: int,
    mode: str,
    device: str,
) -> Tuple[nn.Module, Dict[str, float]]:
    """
    Train domain perceptual VAE with strict zero validation leakage:
      - arena: mode in {'standard', 'equivariant'}
      - arithmetic: mode in {'standard', 'equiv_reg_mlp', 'equiv_linear'}
    """
    set_global_seed(seed)
    if domain == "arithmetic":
        canonical_x = torch.stack([state_to_perceptual_tensor(s) for s in range(ARITH_NUM_STATES)]).to(device)
        target_idx = torch.arange(ARITH_NUM_STATES, dtype=torch.long, device=device)
        train_states, val_states = get_arithmetic_partition()
        train_set = set(train_states)

        if mode == "equiv_linear":
            vae: nn.Module = EquivLinearArithmeticVAE(
                num_states=ARITH_NUM_STATES, state_dim=32, beta=1e-5, scale=12.0
            ).to(device)
            opt = torch.optim.AdamW(vae.decoder.parameters(), lr=5e-3, weight_decay=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-4)
            for _ in range(600):
                vae.train()
                logits = vae.decode_logits(vae.encode(canonical_x, deterministic=True)).view(ARITH_NUM_STATES, -1)
                loss = -(canonical_x * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        else:
            vae = ArithmeticStateVAE(num_states=ARITH_NUM_STATES, state_dim=32, beta=1e-5).to(device)
            src_idx, dst_idx, act_idx = [], [], []
            for s in train_states:
                for op in ARITH_OPS:
                    ns = execute_arith_op(s, op)
                    if ns != s and ns in train_set:
                        src_idx.append(s)
                        dst_idx.append(ns)
                        act_idx.append(ARITH_OP_TO_IDX[op])
            gen = torch.Generator().manual_seed(seed + 900)
            q, _ = torch.linalg.qr(torch.randn(32, 1, generator=gen))
            v1 = (q[:, 0] * 0.24).to(device)
            basis = torch.stack([v1, -v1, 4.0 * v1, -4.0 * v1], dim=0)
            src_t = torch.tensor(src_idx, dtype=torch.long, device=device)
            dst_t = torch.tensor(dst_idx, dtype=torch.long, device=device)
            td = basis[torch.tensor(act_idx, dtype=torch.long, device=device)]
            opt = torch.optim.AdamW(vae.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=400, eta_min=1e-4)
            for _ in range(400):
                vae.train()
                z, mu, lv = vae.encoder(canonical_x)
                rec = -(canonical_x * F.log_softmax(vae.decode_logits(z).view(ARITH_NUM_STATES, -1), dim=-1)).sum(-1).mean()
                kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
                loss = rec + vae.beta * kl
                if mode == "equiv_reg_mlp":
                    loss = loss + 0.5 * (mu[dst_t] - mu[src_t] - td).pow(2).sum(dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()

        vae.eval()
        for p in vae.parameters():
            p.requires_grad = False
        geom = _measure_val_geometry(domain, vae, canonical_x, target_idx, val_states)
        return vae, geom

    # Arena 16x16
    vae = ArenaStateVAE(grid_size=ARENA_SIZE, state_dim=32, beta=1e-5).to(device)
    canonical_x = torch.stack(
        [blob_to_tensor(r, c, ARENA_SIZE) for r in range(ARENA_SIZE) for c in range(ARENA_SIZE)]
    ).to(device)
    target_idx = torch.arange(ARENA_SIZE * ARENA_SIZE, dtype=torch.long, device=device)
    train_cells, val_cells = get_arena_quadrant_partition()
    train_set = set(train_cells)

    src_idx, dst_idx, act_idx = [], [], []
    for r, c in train_cells:
        for op in PRIMITIVES:
            nr, nc = execute_primitive(r, c, op, ARENA_SIZE, boundary="clamp")
            if (nr, nc) != (r, c) and (nr, nc) in train_set:
                src_idx.append(r * ARENA_SIZE + c)
                dst_idx.append(nr * ARENA_SIZE + nc)
                act_idx.append(ARENA_OP_TO_IDX[op])

    gen = torch.Generator().manual_seed(seed + 900)
    q, _ = torch.linalg.qr(torch.randn(32, 2, generator=gen))
    v_up = (q[:, 0] * 1.5).to(device)
    v_right = (q[:, 1] * 1.5).to(device)
    basis = torch.stack([v_up, -v_up, -v_right, v_right], dim=0)
    src_t = torch.tensor(src_idx, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_idx, dtype=torch.long, device=device)
    td = basis[torch.tensor(act_idx, dtype=torch.long, device=device)]

    epochs = 400
    opt = torch.optim.AdamW(vae.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n_states = canonical_x.size(0)
    for _ in range(epochs):
        vae.train()
        z, mu, lv = vae.encoder(canonical_x)
        rec = -(canonical_x.view(n_states, -1) * F.log_softmax(vae.decode_logits(z).view(n_states, -1), dim=-1)).sum(-1).mean()
        kl = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        loss = rec + vae.beta * kl
        if mode == "equivariant":
            loss = loss + 0.5 * (mu[dst_t] - mu[src_t] - td).pow(2).sum(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    geom = _measure_val_geometry(domain, vae, canonical_x, target_idx, val_cells)
    return vae, geom


def _stage1_eval(
    domain: str,
    vae: nn.Module,
    seed: int,
    device: str,
    steps: int | None = None,
    pool_size: int = 4000,
) -> Tuple[ProgramExecutor, VectorQuantizer, Dict[str, float]]:
    """Train exact 56,736-param FiLM-MLP with multi-step rollout consistency strictly inside train split."""
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    if steps is None:
        steps = 2000 if domain == "arithmetic" else 1500

    if domain == "arithmetic":
        train_s, val_s = get_arithmetic_partition()
        train_set = set(train_s)
        canonical_x = torch.stack([state_to_perceptual_tensor(s) for s in range(ARITH_NUM_STATES)]).to(device)
        with torch.no_grad():
            tgt_latents = vae.encode(canonical_x, deterministic=True).detach()

        paths = []
        while len(paths) < pool_size:
            s0 = int(train_s[int(rng.integers(0, len(train_s)))])
            ops = [ARITH_OPS[int(k)] for k in rng.integers(0, 4, size=3)]
            cs = s0
            tgts = []
            ok = True
            for op in ops:
                cs = execute_arith_op(cs, op)
                if cs not in train_set:
                    ok = False
                    break
                tgts.append(cs)
            if ok:
                paths.append((s0, [ARITH_OP_TO_IDX[o] for o in ops], tgts))

        path_x = torch.stack([
            state_to_perceptual_tensor(p[0], jitter=float(rng.uniform(-0.20, 0.20))) for p in paths
        ]).to(device)
        val_tuples = [(s, op, execute_arith_op(s, op)) for s in val_s for op in ARITH_OPS]
        val_x = torch.stack([state_to_perceptual_tensor(t[0]) for t in val_tuples]).to(device)
        val_tok = torch.tensor([ARITH_OP_TO_IDX[t[1]] for t in val_tuples], dtype=torch.long, device=device)
        val_dst = torch.tensor([t[2] for t in val_tuples], dtype=torch.long, device=device)
        val_src = torch.tensor([t[0] for t in val_tuples], dtype=torch.long, device=device)
    else:
        train_c, val_c = get_arena_quadrant_partition()
        train_set = set(train_c)
        canonical_x = torch.stack(
            [blob_to_tensor(r, c, ARENA_SIZE) for r in range(ARENA_SIZE) for c in range(ARENA_SIZE)]
        ).to(device)
        with torch.no_grad():
            tgt_latents = vae.encode(canonical_x, deterministic=True).detach()

        paths = []
        while len(paths) < pool_size:
            r0, c0 = train_c[int(rng.integers(0, len(train_c)))]
            ops = [PRIMITIVES[int(k)] for k in rng.integers(0, 4, size=3)]
            cr, cc = r0, c0
            tgts = []
            ok = True
            for op in ops:
                cr, cc = execute_primitive(cr, cc, op, ARENA_SIZE, boundary="clamp")
                if (cr, cc) not in train_set:
                    ok = False
                    break
                tgts.append(cr * ARENA_SIZE + cc)
            if ok:
                paths.append((r0 * ARENA_SIZE + c0, r0, c0, [ARENA_OP_TO_IDX[o] for o in ops], tgts))

        path_x = torch.stack([
            blob_to_tensor(
                p[1], p[2], ARENA_SIZE,
                jitter_r=float(rng.uniform(-0.20, 0.20)),
                jitter_c=float(rng.uniform(-0.20, 0.20)),
            )
            for p in paths
        ]).to(device)
        val_tuples = [
            (r, c, op, *execute_primitive(r, c, op, ARENA_SIZE, boundary="clamp"))
            for (r, c) in val_c
            for op in PRIMITIVES
        ]
        val_x = torch.stack([blob_to_tensor(t[0], t[1], ARENA_SIZE) for t in val_tuples]).to(device)
        val_tok = torch.tensor([ARENA_OP_TO_IDX[t[2]] for t in val_tuples], dtype=torch.long, device=device)
        val_dst = torch.tensor([t[3] * ARENA_SIZE + t[4] for t in val_tuples], dtype=torch.long, device=device)
        val_src = torch.tensor([t[0] * ARENA_SIZE + t[1] for t in val_tuples], dtype=torch.long, device=device)

    with torch.no_grad():
        path_s0 = vae.encode(path_x, deterministic=True).detach()
    path_s0_idx = torch.tensor([p[0] for p in paths], dtype=torch.long, device=device)
    path_ops = torch.tensor([p[-2] for p in paths], dtype=torch.long, device=device)
    path_tgts = torch.tensor([p[-1] for p in paths], dtype=torch.long, device=device)

    executor = ProgramExecutor(state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128).to(device)
    codebook = VectorQuantizer(num_embeddings=6, embedding_dim=16).to(device)
    opt = torch.optim.AdamW(list(executor.parameters()) + list(codebook.parameters()), lr=1e-3, weight_decay=1e-4)

    bs = 64
    for step in range(steps):
        executor.train()
        bi = torch.randint(0, len(paths), (bs,), device=device)
        curr = path_s0[bi]
        loss = torch.tensor(0.0, device=device)
        if step % 5 == 0:
            pr0 = executor(curr, codebook.get_embedding(torch.full((bs,), 4, dtype=torch.long, device=device)))
            loss = (
                loss
                + F.cross_entropy(vae.decode_logits(pr0).view(bs, -1), path_s0_idx[bi])
                + 0.5 * (pr0 - tgt_latents[path_s0_idx[bi]]).pow(2).sum(dim=-1).mean()
            )
        for k in range(3):
            curr = executor(curr, codebook.get_embedding(path_ops[bi, k]))
            loss = (
                loss
                + F.cross_entropy(vae.decode_logits(curr).view(bs, -1), path_tgts[bi, k])
                + 0.5 * (curr - tgt_latents[path_tgts[bi, k]]).pow(2).sum(dim=-1).mean()
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(executor.parameters(), 1.0)
        opt.step()

    executor.eval()
    with torch.no_grad():
        val_s = vae.encode(val_x, deterministic=True)
        pred_c = torch.argmax(vae.decode_logits(executor(val_s, codebook.get_embedding(val_tok))).view(len(val_tuples), -1), dim=-1)
        acc_card = 100.0 * float((pred_c == val_dst).float().mean().item())
        z_null = codebook.get_embedding(torch.full((len(val_tuples),), 4, dtype=torch.long, device=device))
        pred_n = torch.argmax(vae.decode_logits(executor(val_s, z_null)).view(len(val_tuples), -1), dim=-1)
        acc_null = 100.0 * float((pred_n == val_src).float().mean().item())

        # Measure 3-step open-loop rollout fidelity on sampled trajectories
        r_n = min(512, path_s0.size(0))
        r_curr = path_s0[:r_n]
        for k in range(3):
            r_curr = executor(r_curr, codebook.get_embedding(path_ops[:r_n, k]))
        r_pred = torch.argmax(vae.decode_logits(r_curr).view(r_n, -1), dim=-1)
        acc_roll3 = 100.0 * float((r_pred == path_tgts[:r_n, 2]).float().mean().item())

    return executor, codebook, {"acc_cardinal": acc_card, "acc_null": acc_null, "acc_rollout3": acc_roll3}


def _evaluate_domain_otib(
    domain: str,
    model: NeuralTheorizer,
    seed: int,
    device: str,
) -> Dict[str, float]:
    model.eval()
    if domain == "arithmetic":
        id_ds = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["train"], num_samples=600, is_evaluation=True, seed=seed + 101)
        co_ds = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["comp_ood"], num_samples=600, is_evaluation=True, seed=seed + 102)
        ln_ds = ArithmeticOTIBDataset(generate_arith_length_ood(20, 4, 8, seed=seed), num_samples=600, is_evaluation=True, seed=seed + 103)
        prim_items = get_arith_primitive_eval_dataset()
    else:
        id_ds = ContinuousArenaDataset(SPLIT_PROGRAMS[0.33]["train"], num_samples=600, is_evaluation=True, seed=seed + 101)
        co_ds = ContinuousArenaDataset(SPLIT_PROGRAMS[0.33]["comp_ood"], num_samples=600, is_evaluation=True, seed=seed + 102)
        ln_ds = ContinuousArenaDataset(generate_length_ood_programs(20, 4, 8, seed=seed), num_samples=600, is_evaluation=True, seed=seed + 103)
        prim_items = get_arena_primitive_eval_dataset()

    out: Dict[str, float] = {}
    with torch.no_grad():
        for name, ds, k_val in [("id", id_ds, 4), ("comp", co_ds, 4), ("length", ln_ds, 10)]:
            xs = torch.stack([it["xs"] for it in ds.data]).to(device)
            ys = torch.stack([it["ys"] for it in ds.data]).to(device)
            xq = torch.stack([it["xq"] for it in ds.data]).to(device)
            yq = torch.stack([it["yq"] for it in ds.data]).to(device)
            s_ok, t_ok, *_ = model.evaluate_transfer_greedy(xs, ys, xq, yq, K=k_val)
            out[f"{name}_self_ex"] = 100.0 * float(s_ok.float().mean().item())
            out[f"{name}_transf"] = 100.0 * float(t_ok.float().mean().item())

        px = torch.stack([it["x"] for it in prim_items]).to(device)
        py = torch.stack([it["y"] for it in prim_items]).to(device)
        gt_idx = torch.argmax(py.view(py.size(0), -1), dim=-1)
        sx = model.encode(px)
        covered = torch.zeros(px.size(0), dtype=torch.bool, device=device)
        for c_idx in range(model.num_primitives):
            z = model.codebook.get_embedding(torch.full((px.size(0),), c_idx, dtype=torch.long, device=device))
            pred_idx = torch.argmax(model.decode(model.executor(sx, z)).view(px.size(0), -1), dim=-1)
            covered = covered | (pred_idx == gt_idx)
        out["primitiveness"] = 100.0 * float(covered.float().mean().item())

    return out


@torch.no_grad()
def _evaluate_arith_neo_search(
    vae: nn.Module,
    executor: ProgramExecutor,
    codebook: VectorQuantizer,
    seed: int,
    device: str,
    beam: int = 16,
    lambda_mdl: float = 0.95,
) -> Dict[str, float]:
    """Evaluate NEO-S MDL beam search over grounded Stage-1 ProgramExecutor on OTIB-Arithmetic."""
    id_ds = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["train"], num_samples=600, is_evaluation=True, seed=seed + 101)
    co_ds = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["comp_ood"], num_samples=600, is_evaluation=True, seed=seed + 102)
    ln_ds = ArithmeticOTIBDataset(generate_arith_length_ood(20, 4, 8, seed=seed), num_samples=600, is_evaluation=True, seed=seed + 103)

    embs = codebook.get_embedding(torch.arange(5, device=device))
    out: Dict[str, float] = {}
    for name, ds, K in [("id", id_ds, 4), ("comp", co_ds, 4), ("length", ln_ds, 10)]:
        xs = torch.stack([it["xs"] for it in ds.data]).to(device)
        ys = torch.stack([it["ys"] for it in ds.data]).to(device)
        xq = torch.stack([it["xq"] for it in ds.data]).to(device)
        yq = torch.stack([it["yq"] for it in ds.data]).to(device)
        B = xs.size(0)
        sy = vae.encode(ys, True)
        beams_s = vae.encode(xs, True).unsqueeze(1)
        beams_seq = torch.full((B, 1, 0), 4, dtype=torch.long, device=device)
        best_seq = torch.full((B, K), 4, dtype=torch.long, device=device)
        best_k = torch.zeros(B, dtype=torch.long, device=device)
        best_score = torch.full((B,), float("inf"), device=device)

        for k in range(K):
            n_ops = 5 if k == 0 else 4  # Allow NULL=4 only as 1-step termination
            M = beams_s.size(1)
            s_flat = beams_s.unsqueeze(2).expand(B, M, n_ops, -1).reshape(B * M * n_ops, -1)
            z_flat = embs[:n_ops].view(1, 1, n_ops, -1).expand(B, M, n_ops, -1).reshape(B * M * n_ops, -1)
            next_s = executor(s_flat, z_flat).view(B, M * n_ops, -1)
            logits = vae.decode_logits(next_s.view(B * M * n_ops, -1)).view(B, M * n_ops, -1)
            tgt = ys.view(B, -1).argmax(-1).unsqueeze(1).expand(B, M * n_ops)
            ce = F.cross_entropy(logits.reshape(-1, ARITH_NUM_STATES), tgt.reshape(-1), reduction="none").view(B, M * n_ops)
            mdl_ce = ce / (lambda_mdl ** k)

            step_min, step_idx = mdl_ce.min(dim=1)
            imp = step_min < best_score
            if imp.any():
                b_idx = torch.arange(B, device=device)[imp]
                wm = step_idx[imp] // n_ops
                wo = step_idx[imp] % n_ops
                best_seq[imp, : k + 1] = torch.cat([beams_seq[b_idx, wm], wo.unsqueeze(1)], dim=1)
                best_seq[imp, k + 1 :] = 4
                best_k[imp] = k
                best_score[imp] = step_min[imp]

            # Keep active non-NULL beam hypotheses
            if k == 0:
                next_s_4 = next_s[:, :4, :]
                op_lim = 4
            else:
                next_s_4 = next_s
                op_lim = 4
            dist = (next_s_4 - sy.unsqueeze(1)).pow(2).sum(-1)
            top_k = min(beam, next_s_4.size(1))
            _, top_idx = torch.topk(dist, k=top_k, dim=1, largest=False)
            b_ar = torch.arange(B, device=device).unsqueeze(1)
            beams_s = next_s_4[b_ar, top_idx]
            par = top_idx // op_lim
            op = top_idx % op_lim
            beams_seq = torch.cat([beams_seq[b_ar, par], op.unsqueeze(-1)], dim=-1)

        def _exec_seq(x_in: torch.Tensor) -> torch.Tensor:
            cs = vae.encode(x_in, True)
            all_s = []
            for k in range(K):
                cs = executor(cs, codebook.get_embedding(best_seq[:, k]))
                all_s.append(cs)
            st = torch.stack(all_s, dim=1)
            fs = st[torch.arange(B, device=device), best_k]
            return vae.decode_logits(fs).view(B, -1).argmax(-1)

        out[f"{name}_self_ex"] = 100.0 * float((_exec_seq(xs) == ys.view(B, -1).argmax(-1)).float().mean().item())
        out[f"{name}_transf"] = 100.0 * float((_exec_seq(xq) == yq.view(B, -1).argmax(-1)).float().mean().item())
    return out


def _train_domain_neo(
    domain: str,
    vae: nn.Module,
    seed: int,
    device: str,
    num_samples: int = 10000,
    epochs: int | None = None,
    batch_size: int = 256,
    stage1_executor: ProgramExecutor | None = None,
    stage1_codebook: VectorQuantizer | None = None,
    freeze_executor_stage2: bool = False,
) -> Dict[str, float]:
    set_global_seed(seed)
    if epochs is None:
        epochs = 50 if domain == "arena" else 35

    neo = NeuralTheorizer(
        state_vae=vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128,
        num_primitives=6, commitment_cost=0.25, lambda_mdl=0.95,
    ).to(device)

    if stage1_executor is not None and stage1_codebook is not None:
        neo.executor.load_state_dict(stage1_executor.state_dict())
        neo.codebook.load_state_dict(stage1_codebook.state_dict())

    base_lr = 1e-3 if (domain == "arena" and freeze_executor_stage2) else 5e-4
    if freeze_executor_stage2:
        for p in neo.executor.parameters():
            p.requires_grad = False
        for p in neo.codebook.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW([{"params": neo.programmer.parameters(), "lr": base_lr}], weight_decay=1e-2)
    else:
        opt = torch.optim.AdamW(
            [
                {"params": neo.programmer.parameters(), "lr": 5e-4 * 0.25},
                {"params": list(neo.executor.parameters()) + list(neo.codebook.parameters()), "lr": 5e-4},
            ],
            weight_decay=1e-2,
        )

    if domain == "arithmetic":
        train_ds = ArithmeticOTIBDataset(ARITH_SPLIT_PROGRAMS["train"], num_samples=num_samples, is_evaluation=False, seed=seed)
    else:
        train_ds = ContinuousArenaDataset(SPLIT_PROGRAMS[0.33]["train"], num_samples=num_samples, is_evaluation=False, seed=seed)

    all_x = torch.stack([d["x"] for d in train_ds.data]).to(device)
    all_y = torch.stack([d["y"] for d in train_ds.data]).to(device)

    steps_per_ep = (num_samples + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.1 * total_steps))
    step = 0

    for _ in range(epochs):
        neo.train()
        perm = torch.randperm(num_samples, device=device)
        for start in range(0, num_samples, batch_size):
            idx = perm[start : start + batch_size]
            bx, by = all_x[idx], all_y[idx]
            if step < warmup_steps:
                fac = step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                fac = 0.05 + 0.5 * 0.95 * (1.0 + np.cos(np.pi * prog))

            if freeze_executor_stage2:
                opt.param_groups[0]["lr"] = base_lr * fac
            else:
                opt.param_groups[0]["lr"] = 5e-4 * 0.25 * fac
                opt.param_groups[1]["lr"] = 5e-4 * fac
            tau = 0.3 + (step / max(1, total_steps)) * (0.1 - 0.3)

            res = neo.forward_train(bx, by, K=4, temperature=tau)
            rec_tgt = res["best_recon_logits"] if res.get("best_recon_logits") is not None else res["best_recon"]
            loss, *_ = compute_neo_total_loss(
                recon_y=rec_tgt,
                target_y=by,
                vq_loss=res["vq_loss"] if not freeze_executor_stage2 else torch.tensor(0.0, device=device),
                states=res["states"],
                state_vae=neo.state_vae,
                lambda_rec=1.0,
                lambda_vq=0.0 if freeze_executor_stage2 else 1.0,
                lambda_grounding=0.0 if freeze_executor_stage2 else 0.1,
                is_logits=res.get("best_recon_logits") is not None,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(neo.parameters(), 1.0)
            opt.step()
            step += 1

    return _evaluate_domain_otib(domain, neo, seed=seed, device=device)


def _summarize(per_seed: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = list(next(iter(per_seed.values())).keys())
    return {
        k: {
            "mean": float(np.mean([per_seed[s][k] for s in per_seed])),
            "sample_sd_ddof1": float(np.std([per_seed[s][k] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0,
        }
        for k in keys
    }


def _aggregate_summary(elapsed: float, samples: int, batch_size: int) -> None:
    summary: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 2),
        "training_regime": {"samples": samples, "batch_size": batch_size, "arena_epochs": 50, "arithmetic_epochs": 35},
        "domains": {},
    }
    for domain in ("arithmetic", "arena"):
        files = sorted(OUT_DIR.glob(f"e6_{domain}_seed_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
        if not files:
            continue
        first = json.loads(files[0].read_text(encoding="utf-8"))
        geom_keys = list(first["geometry"].keys())
        s1_keys = list(first["stage1_film_mlp"].keys())
        ot_keys = list(first["otib"].keys())

        geom_agg = {k: {} for k in geom_keys}
        s1_agg = {k: {} for k in s1_keys}
        ot_agg = {k: {} for k in ot_keys}
        seeds_found = []
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            sk = str(d["seed"])
            seeds_found.append(d["seed"])
            for k in geom_keys:
                geom_agg[k][sk] = d["geometry"][k]
            for k in s1_keys:
                s1_agg[k][sk] = d["stage1_film_mlp"][k]
            for k in ot_keys:
                ot_agg[k][sk] = d["otib"][k]

        summary["domains"][domain] = {
            "seeds": seeds_found,
            "geometry": {k: {"per_seed": geom_agg[k], "stats": _summarize(geom_agg[k])} for k in geom_keys},
            "stage1_film_mlp": {k: {"per_seed": s1_agg[k], "stats": _summarize(s1_agg[k])} for k in s1_keys},
            "otib": {k: {"per_seed": ot_agg[k], "stats": _summarize(ot_agg[k])} for k in ot_keys},
        }

    out_path = OUT_DIR / "e6_extended_summary.json"
    out_txt = json.dumps(summary, indent=2)
    out_path.write_text(out_txt, encoding="utf-8")
    sha = hashlib.sha256(out_txt.encode("utf-8")).hexdigest()
    (OUT_DIR / "e6_extended_summary.sha256").write_text(f"{sha}  e6_extended_summary.json\n", encoding="utf-8")
    print(f"\nSaved E6 summary -> {out_path} ({summary['elapsed_seconds']}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", nargs="+", default=["arithmetic", "arena"], choices=["arithmetic", "arena"])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    for domain in args.domains:
        device = ("cuda" if (domain == "arena" and torch.cuda.is_available()) else "cpu") if args.device == "auto" else args.device
        for seed in args.seeds:
            sp = OUT_DIR / f"e6_{domain}_seed_{seed}.json"
            if sp.exists() and not args.force:
                print(f"[{domain} | seed={seed}] cached at {sp.name}, skipping.", flush=True)
                continue
            print(f"\n=== E6 [{domain.upper()} | seed={seed} | dev={device}] ===", flush=True)

            if domain == "arithmetic":
                std_vae, g_std = _train_domain_vae("arithmetic", seed, "standard", device)
                reg_vae, g_reg = _train_domain_vae("arithmetic", seed, "equiv_reg_mlp", device)
                eq_vae, g_eq = _train_domain_vae("arithmetic", seed, "equiv_linear", device)
                print(f"  Geom STD={g_std['val_mean_pairwise_cos']:.3f} | RegMLP={g_reg['val_mean_pairwise_cos']:.3f} | EquivLin={g_eq['val_mean_pairwise_cos']:.3f} (recon {g_eq['recon_acc']:.1f}%)", flush=True)

                ex_std, cb_std, s1_std = _stage1_eval("arithmetic", std_vae, seed, device)
                _, _, s1_reg = _stage1_eval("arithmetic", reg_vae, seed, device)
                ex_eq, cb_eq, s1_eq = _stage1_eval("arithmetic", eq_vae, seed, device)
                print(f"  Stage1 val_card -> STD: {s1_std['acc_cardinal']:.1f}% | RegMLP: {s1_reg['acc_cardinal']:.1f}% | EquivLin: {s1_eq['acc_cardinal']:.1f}% (roll3={s1_eq['acc_rollout3']:.1f}%)", flush=True)

                m_std_j = _train_domain_neo("arithmetic", std_vae, seed, device, args.samples, 35, args.batch_size)
                m_eq_st = _train_domain_neo(
                    "arithmetic", eq_vae, seed, device, args.samples, 35, args.batch_size,
                    stage1_executor=ex_eq, stage1_codebook=cb_eq, freeze_executor_stage2=True,
                )
                m_std_search = _evaluate_arith_neo_search(std_vae, ex_std, cb_std, seed, device)
                m_eq_search = _evaluate_arith_neo_search(eq_vae, ex_eq, cb_eq, seed, device)
                print(f"  Joint STD={m_std_j['comp_transf']:.1f}% | Amortized Staged={m_eq_st['comp_transf']:.1f}% | NEO-S STD={m_std_search['comp_transf']:.1f}% | NEO-S EquivLin={m_eq_search['comp_transf']:.1f}% (ID={m_eq_search['id_transf']:.1f}%, Len={m_eq_search['length_transf']:.1f}%)", flush=True)

                payload = {
                    "domain": domain,
                    "seed": seed,
                    "geometry": {"standard_vae": g_std, "equiv_reg_mlp": g_reg, "equiv_linear": g_eq},
                    "stage1_film_mlp": {"standard_vae": s1_std, "equiv_reg_mlp": s1_reg, "equiv_linear": s1_eq},
                    "otib": {
                        "standard_joint": m_std_j,
                        "equivariant_staged_amortized": m_eq_st,
                        "standard_neo_search": m_std_search,
                        "equivariant_neo_search": m_eq_search,
                    },
                }
            else:
                std_vae, g_std = _train_domain_vae("arena", seed, "standard", device)
                eq_vae, g_eq = _train_domain_vae("arena", seed, "equivariant", device)
                print(f"  Geom STD={g_std['val_mean_pairwise_cos']:.3f} | EQ={g_eq['val_mean_pairwise_cos']:.3f} (cv={g_eq['val_norm_cv']:.3f}, recon={g_eq['recon_acc']:.1f}%)", flush=True)

                _, _, s1_std = _stage1_eval("arena", std_vae, seed, device)
                ex_eq, cb_eq, s1_eq = _stage1_eval("arena", eq_vae, seed, device)
                print(f"  Stage1 val_card -> STD: {s1_std['acc_cardinal']:.1f}% (roll3={s1_std['acc_rollout3']:.1f}%) | EQ: {s1_eq['acc_cardinal']:.1f}% (roll3={s1_eq['acc_rollout3']:.1f}%)", flush=True)

                m_std_j = _train_domain_neo("arena", std_vae, seed, device, args.samples, 50, args.batch_size)
                m_eq_j = _train_domain_neo("arena", eq_vae, seed, device, args.samples, 50, args.batch_size)
                m_eq_st = _train_domain_neo(
                    "arena", eq_vae, seed, device, args.samples, 50, args.batch_size,
                    stage1_executor=ex_eq, stage1_codebook=cb_eq, freeze_executor_stage2=True,
                )
                print(f"  OTIB Comp -> JointSTD={m_std_j['comp_transf']:.1f}% | JointEQ={m_eq_j['comp_transf']:.1f}% | StagedEQ={m_eq_st['comp_transf']:.1f}% (ID={m_eq_st['id_transf']:.1f}%, Len={m_eq_st['length_transf']:.1f}%, Prim={m_eq_st['primitiveness']:.1f}%)", flush=True)

                payload = {
                    "domain": domain,
                    "seed": seed,
                    "geometry": {"standard_vae": g_std, "equivariant_vae": g_eq},
                    "stage1_film_mlp": {"standard_vae": s1_std, "equivariant_vae": s1_eq},
                    "otib": {
                        "standard_joint": m_std_j,
                        "equivariant_joint": m_eq_j,
                        "equivariant_staged": m_eq_st,
                    },
                }

            sp.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _aggregate_summary(time.time() - t0, args.samples, args.batch_size)


if __name__ == "__main__":
    main()
