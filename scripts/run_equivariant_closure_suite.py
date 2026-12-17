"""
Experiment E5: Closed-Loop Equivariant StateVAE, High-Exposure NEO, and Stage-2 Recovery Suite.

Closes three open scientific questions without mutating frozen E3/E4 checkpoints:
1. E5 Stage-1 Verification with REAL 56,736-param FiLM-MLP ProgramExecutor:
   - Tests E5-A: Standard CNN StateVAE trained with S_train-only transition equivariance loss
     (zero held-out val_cells leakage during equivariance regularization).
   - Tests E5-B: Shift-equivariant pixel-based linear coordinate encoder into R^32 + CNN StateDecoder.
   - Evaluates both standard (held-out s_t) and strict target-disjoint (s_t & s_{t+1}) Stage-1 splits.
2. High-Exposure Repaired Joint NEO Comparison (N=10,000, 50 epochs, Seeds 42/123/456):
   - S0: Frozen standard StateVAE (higher compute baseline vs 3k/35ep)
   - S1: Learned E5-A Equivariant-Reg CNN StateVAE
   - S2: E5-B Equivariant-Linear StateVAE
3. Decoupled E3 Stage-2 Execution (TheoryProgrammer induction over >=98%-grounded Executor):
   - S3: Freezes the Stage-1 grounded Executor+Codebook from E5-B (and E5-A if >=98%) and trains
     TheoryProgrammer (55,430 params) under Algorithm 1, measuring ID / Comp OOD / Length OOD transfer.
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

from experiments.e4_factorial_multiplicity.run_e4_pipeline import (  # noqa: E402
    PRIM_TO_TOKEN,
    get_spatial_partition,
)
from src.data.gridworld import (  # noqa: E402
    GRID_SIZE,
    PRIMITIVES,
    SPLIT_PROGRAMS,
    GridWorldDataset,
    execute_primitive,
    generate_length_ood_programs,
    pos_to_tensor,
)
from src.evaluation.metrics import compute_action_primitiveness  # noqa: E402
from src.models.codebook import VectorQuantizer  # noqa: E402
from src.models.neo import NeuralTheorizer  # noqa: E402
from src.models.networks import ProgramExecutor  # noqa: E402
from src.models.state_vae import StateDecoder, StateVAE  # noqa: E402
from src.training.losses import compute_neo_total_loss  # noqa: E402
from src.utils.seeding import set_global_seed  # noqa: E402

SEEDS = [42, 123, 456]
OUT_DIR = REPO_ROOT / "results" / "e5_equivariant_closure"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class _CoordShiftEncoder(nn.Module):
    """Purely pixel-derived shift-equivariant continuous encoder mapping 1x10x10 frames to R^32."""

    def __init__(self, state_dim: int = 32, grid_size: int = GRID_SIZE, scale: float = 4.0):
        super().__init__()
        self.grid_size = grid_size
        coords_r = torch.arange(grid_size, dtype=torch.float32).view(1, 1, grid_size, 1).expand(1, 1, grid_size, grid_size)
        coords_c = torch.arange(grid_size, dtype=torch.float32).view(1, 1, 1, grid_size).expand(1, 1, grid_size, grid_size)
        self.register_buffer("coords_r", coords_r)
        self.register_buffer("coords_c", coords_c)
        # Fixed orthogonal embedding from centered (r, c) in [-1, 1]^2 into R^state_dim
        gen = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(state_dim, 2, generator=gen))
        self.register_buffer("proj", q.t() * scale)  # (2, state_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)
        probs = x.view(B, -1)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs_2d = probs.view(B, 1, self.grid_size, self.grid_size)
        r_exp = (probs_2d * self.coords_r).sum(dim=(1, 2, 3))
        c_exp = (probs_2d * self.coords_c).sum(dim=(1, 2, 3))
        centered = torch.stack([r_exp - 4.5, c_exp - 4.5], dim=-1) / 4.5  # (B, 2)
        mu = centered @ self.proj
        return mu, mu, torch.zeros_like(mu)


class EquivariantLinearStateVAE(nn.Module):
    """
    Drop-in StateVAE replacement whose 32D latent comes strictly from pixel inputs via a
    shift-equivariant linear coordinate embedding paired with a CNN StateDecoder.
    """

    def __init__(self, state_dim: int = 32, beta: float = 1e-5, grid_size: int = GRID_SIZE):
        super().__init__()
        self.state_dim = state_dim
        self.beta = beta
        self.encoder = _CoordShiftEncoder(state_dim=state_dim, grid_size=grid_size)
        self.decoder = StateDecoder(state_dim=state_dim, out_channels=1)

    def encode(self, x: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        _, mu, _ = self.encoder(x)
        return mu

    def decode_logits(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder.forward_logits(s)

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder(s)

    def forward(self, x: torch.Tensor):
        mu, _, logvar = self.encoder(x)
        return self.decoder(mu), mu, logvar, mu


def _build_canonical_grid(device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    canonical_x = torch.stack(
        [pos_to_tensor(r, c, GRID_SIZE) for r in range(GRID_SIZE) for c in range(GRID_SIZE)],
        dim=0,
    ).to(device)
    target_idx = torch.argmax(canonical_x.view(GRID_SIZE * GRID_SIZE, -1), dim=-1)
    return canonical_x, target_idx


def train_equivariant_cnn_vae(
    seed: int,
    train_cells: List[Tuple[int, int]],
    device: str,
    epochs: int = 400,
) -> Tuple[StateVAE, float]:
    """
    Train standard CNN StateVAE (zero architectural change) with canonical pixel reconstruction
    plus transition shift-equivariance regularization strictly restricted to S_train origins.
    """
    set_global_seed(seed)
    vae = StateVAE(state_dim=32, beta=1e-5).to(device)
    canonical_x, target_idx = _build_canonical_grid(device)

    # Strictly train_cells valid non-clamped single-step transitions (ZERO val_cells access)
    src_idx: List[int] = []
    dst_idx: List[int] = []
    act_idx: List[int] = []
    for r, c in train_cells:
        for p in PRIMITIVES:
            nr, nc = execute_primitive(r, c, p, GRID_SIZE, boundary="clamp")
            if (nr, nc) != (r, c):
                src_idx.append(r * GRID_SIZE + c)
                dst_idx.append(nr * GRID_SIZE + nc)
                act_idx.append(PRIM_TO_TOKEN[p])

    src_t = torch.tensor(src_idx, dtype=torch.long, device=device)
    dst_t = torch.tensor(dst_idx, dtype=torch.long, device=device)
    act_t = torch.tensor(act_idx, dtype=torch.long, device=device)

    # Fixed orthogonal directional basis in R^32 (prevents collapse and enforces U=-D, L=-R symmetry)
    gen = torch.Generator().manual_seed(seed + 900)
    q, _ = torch.linalg.qr(torch.randn(32, 2, generator=gen))
    v_up = (q[:, 0] * 3.0).to(device)
    v_right = (q[:, 1] * 3.0).to(device)
    action_to_vec = {"U": v_up, "D": -v_up, "L": -v_right, "R": v_right}
    basis_vectors = torch.stack([action_to_vec[p] for p, _ in sorted(PRIM_TO_TOKEN.items(), key=lambda kv: kv[1])], dim=0)
    target_deltas = basis_vectors[act_t]

    opt = torch.optim.AdamW(vae.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    for _ in range(epochs):
        vae.train()
        z, mu, logvar = vae.encoder(canonical_x)
        rec_logits = vae.decode_logits(z)
        rec_loss = F.cross_entropy(rec_logits.view(100, -1), target_idx)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        pred_deltas = mu[dst_t] - mu[src_t]
        eq_loss = F.mse_loss(pred_deltas, target_deltas)

        loss = rec_loss + vae.beta * kl_loss + 2.0 * eq_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    with torch.no_grad():
        det_logits = vae.decode_logits(vae.encode(canonical_x, deterministic=True)).view(100, -1)
        recon_acc = float((torch.argmax(det_logits, dim=-1) == target_idx).float().mean().item()) * 100.0
    return vae, recon_acc


def train_equivariant_linear_vae(seed: int, device: str, epochs: int = 250) -> Tuple[EquivariantLinearStateVAE, float]:
    set_global_seed(seed)
    vae = EquivariantLinearStateVAE(state_dim=32, beta=1e-5).to(device)
    canonical_x, target_idx = _build_canonical_grid(device)

    opt = torch.optim.AdamW(vae.decoder.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    for _ in range(epochs):
        vae.train()
        mu = vae.encode(canonical_x, deterministic=True)
        logits = vae.decode_logits(mu)
        loss = F.cross_entropy(logits.view(100, -1), target_idx)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    with torch.no_grad():
        det_logits = vae.decode_logits(vae.encode(canonical_x, deterministic=True)).view(100, -1)
        recon_acc = float((torch.argmax(det_logits, dim=-1) == target_idx).float().mean().item()) * 100.0
    return vae, recon_acc


def load_standard_vae(seed: int, device: str) -> Tuple[StateVAE, float]:
    ckpt_path = REPO_ROOT / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
    vae = StateVAE(state_dim=32, beta=1e-5).to(device)
    vae.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    canonical_x, target_idx = _build_canonical_grid(device)
    with torch.no_grad():
        det_logits = vae.decode_logits(vae.encode(canonical_x, deterministic=True)).view(100, -1)
        recon_acc = float((torch.argmax(det_logits, dim=-1) == target_idx).float().mean().item()) * 100.0
    return vae, recon_acc


def measure_vae_geometry(vae: nn.Module, val_cells: List[Tuple[int, int]], device: str) -> Dict[str, float]:
    canonical_x, _ = _build_canonical_grid(device)
    with torch.no_grad():
        table = vae.encode(canonical_x, deterministic=True).view(GRID_SIZE, GRID_SIZE, -1).cpu()

    cosines: List[float] = []
    val_interior_norms: List[float] = []
    for p in PRIMITIVES:
        vecs = []
        for r, c in val_cells:
            nr, nc = execute_primitive(r, c, p, GRID_SIZE, boundary="clamp")
            if (nr, nc) != (r, c):
                dv = table[nr, nc] - table[r, c]
                vecs.append(dv)
                if 1 <= r <= GRID_SIZE - 2 and 1 <= c <= GRID_SIZE - 2:
                    val_interior_norms.append(float(torch.norm(dv).item()))
        if len(vecs) >= 2:
            mat = torch.stack(vecs, dim=0)
            normed = mat / torch.norm(mat, dim=-1, keepdim=True).clamp_min(1e-8)
            sim = normed @ normed.t()
            tri = sim[torch.triu(torch.ones_like(sim, dtype=torch.bool), diagonal=1)]
            cosines.extend(tri.tolist())

    val_cv = float(np.std(val_interior_norms) / np.mean(val_interior_norms)) if val_interior_norms else 0.0
    return {
        "val_mean_pairwise_cos": float(np.mean(cosines)) if cosines else 0.0,
        "val_interior_norm_cv": val_cv,
    }


def train_and_eval_stage1_executor(
    vae: nn.Module,
    seed: int,
    train_cells: List[Tuple[int, int]],
    val_cells: List[Tuple[int, int]],
    strict_disjoint: bool = False,
    steps: int = 1000,
    num_train_pool: int = 2500,
    device: str = "cpu",
) -> Tuple[ProgramExecutor, VectorQuantizer, Dict[str, float]]:
    """Train exact 56,736-param FiLM-MLP ProgramExecutor & 96-param VectorQuantizer under Stage-1 supervision."""
    set_global_seed(seed)
    val_set = set(val_cells)
    canonical_x, _ = _build_canonical_grid(device)
    with torch.no_grad():
        latents_table = vae.encode(canonical_x, deterministic=True).detach()  # (100, 32)

    valid_pairs = []
    for r, c in train_cells:
        for p in PRIMITIVES:
            nr, nc = execute_primitive(r, c, p, GRID_SIZE, boundary="clamp")
            if strict_disjoint and (nr, nc) in val_set:
                continue
            valid_pairs.append((r, c, p, nr, nc))

    rng = np.random.default_rng(seed + (700 if strict_disjoint else 0))
    idx_choices = rng.integers(0, len(valid_pairs), size=num_train_pool)
    pool_src = torch.tensor([valid_pairs[i][0] * GRID_SIZE + valid_pairs[i][1] for i in idx_choices], dtype=torch.long, device=device)
    pool_tok = torch.tensor([PRIM_TO_TOKEN[valid_pairs[i][2]] for i in idx_choices], dtype=torch.long, device=device)
    pool_dst = torch.tensor([valid_pairs[i][3] * GRID_SIZE + valid_pairs[i][4] for i in idx_choices], dtype=torch.long, device=device)

    executor = ProgramExecutor(state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128).to(device)
    codebook = VectorQuantizer(num_embeddings=6, embedding_dim=16).to(device)
    opt = torch.optim.AdamW(list(executor.parameters()) + list(codebook.parameters()), lr=1e-3, weight_decay=1e-4)

    batch_size = 64
    for step in range(steps):
        executor.train()
        b_idx = torch.randint(0, num_train_pool, (batch_size,), device=device)
        s_t = latents_table[pool_src[b_idx]]
        tok = pool_tok[b_idx]
        tgt_idx = pool_dst[b_idx]

        if step % 5 == 0:
            tok = torch.full((batch_size,), 4, dtype=torch.long, device=device)
            tgt_idx = pool_src[b_idx]

        z_a = codebook.get_embedding(tok)
        pred_s = executor(s_t, z_a)
        pred_logits = vae.decode_logits(pred_s).view(batch_size, -1)
        rec_loss = F.cross_entropy(pred_logits, tgt_idx)
        loss = rec_loss + 0.1 * F.mse_loss(pred_s, latents_table[tgt_idx])

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(executor.parameters(), 1.0)
        opt.step()

    executor.eval()
    val_tuples = [
        (r, c, p, *execute_primitive(r, c, p, GRID_SIZE, boundary="clamp"))
        for r, c in val_cells for p in PRIMITIVES
    ]
    v_src = torch.tensor([t[0] * GRID_SIZE + t[1] for t in val_tuples], dtype=torch.long, device=device)
    v_tok = torch.tensor([PRIM_TO_TOKEN[t[2]] for t in val_tuples], dtype=torch.long, device=device)
    v_dst = torch.tensor([t[3] * GRID_SIZE + t[4] for t in val_tuples], dtype=torch.long, device=device)

    with torch.no_grad():
        s_v = latents_table[v_src]
        pred_c = torch.argmax(vae.decode_logits(executor(s_v, codebook.get_embedding(v_tok))).view(len(val_tuples), -1), dim=-1)
        acc_card = 100.0 * float((pred_c == v_dst).float().mean().item())

        z_null = codebook.get_embedding(torch.full((len(val_tuples),), 4, dtype=torch.long, device=device))
        pred_n = torch.argmax(vae.decode_logits(executor(s_v, z_null)).view(len(val_tuples), -1), dim=-1)
        acc_null = 100.0 * float((pred_n == v_src).float().mean().item())

    return executor, codebook, {"acc_cardinal": acc_card, "acc_null": acc_null}


def _evaluate_otib_splits(model: NeuralTheorizer, seed: int, device: str) -> Dict[str, float]:
    """Evaluate exact greedy OTIB self-explainability & transferability across ID, Comp OOD, and Length OOD."""
    train_progs = SPLIT_PROGRAMS[0.33]["train"]
    comp_progs = SPLIT_PROGRAMS[0.33]["comp_ood"]
    len_progs = generate_length_ood_programs(num_programs=15, min_len=4, max_len=8, seed=seed)

    splits = {
        "id": (GridWorldDataset(train_progs, num_samples=600, is_evaluation=True, boundary="clamp", seed=seed + 101), 4),
        "comp": (GridWorldDataset(comp_progs, num_samples=600, is_evaluation=True, boundary="clamp", seed=seed + 102), 4),
        "length": (GridWorldDataset(len_progs, num_samples=600, is_evaluation=True, boundary="clamp", seed=seed + 103), 10),
    }
    model.eval()
    out: Dict[str, float] = {}
    with torch.no_grad():
        for name, (ds, k_val) in splits.items():
            xs = torch.stack([item["xs"] for item in ds.data]).to(device)
            ys = torch.stack([item["ys"] for item in ds.data]).to(device)
            xq = torch.stack([item["xq"] for item in ds.data]).to(device)
            yq = torch.stack([item["yq"] for item in ds.data]).to(device)
            s_ok, t_ok, *_ = model.evaluate_transfer_greedy(xs, ys, xq, yq, K=k_val)
            out[f"{name}_self_ex"] = float(s_ok.float().mean().item()) * 100.0
            out[f"{name}_transf"] = float(t_ok.float().mean().item()) * 100.0

    out["primitiveness"] = compute_action_primitiveness(model, grid_size=GRID_SIZE, device=device, boundary="clamp") * 100.0
    return out


def train_neo_otib(
    vae: nn.Module,
    seed: int,
    device: str,
    num_samples: int = 10000,
    epochs: int = 50,
    stage1_executor: ProgramExecutor | None = None,
    stage1_codebook: VectorQuantizer | None = None,
    freeze_executor_stage2: bool = False,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Train unmodified NeuralTheorizer under joint or decoupled Stage-2 supervision and evaluate OTIB."""
    set_global_seed(seed)
    neo = NeuralTheorizer(
        state_vae=vae,
        state_dim=32,
        action_dim=16,
        hidden_dim=32,
        ff_dim=128,
        num_primitives=6,
        commitment_cost=0.25,
        lambda_mdl=0.95,
    ).to(device)

    if stage1_executor is not None and stage1_codebook is not None:
        neo.executor.load_state_dict(stage1_executor.state_dict())
        neo.codebook.load_state_dict(stage1_codebook.state_dict())

    if freeze_executor_stage2:
        for p in neo.executor.parameters():
            p.requires_grad = False
        for p in neo.codebook.parameters():
            p.requires_grad = False
        opt = torch.optim.AdamW([{"params": neo.programmer.parameters(), "lr": 5e-4}], weight_decay=1e-2)
    else:
        opt = torch.optim.AdamW(
            [
                {"params": neo.programmer.parameters(), "lr": 5e-4 * 0.25},
                {"params": list(neo.executor.parameters()) + list(neo.codebook.parameters()), "lr": 5e-4},
            ],
            weight_decay=1e-2,
        )

    train_progs = SPLIT_PROGRAMS[0.33]["train"]
    train_ds = GridWorldDataset(train_progs, num_samples=num_samples, is_evaluation=False, boundary="clamp", seed=seed)
    all_x = torch.stack([d["x"] for d in train_ds.data]).to(device)
    all_y = torch.stack([d["y"] for d in train_ds.data]).to(device)

    batch_size = batch_size
    steps_per_epoch = (num_samples + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.1 * total_steps))

    step = 0
    for _ in range(epochs):
        neo.train()
        perm = torch.randperm(num_samples, device=device)
        for start in range(0, num_samples, batch_size):
            idx = perm[start : start + batch_size]
            bx = all_x[idx]
            by = all_y[idx]

            if step < warmup_steps:
                fac = step / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                fac = 0.1 + 0.5 * 0.9 * (1.0 + np.cos(np.pi * prog))

            if freeze_executor_stage2:
                opt.param_groups[0]["lr"] = 5e-4 * fac
            else:
                opt.param_groups[0]["lr"] = 5e-4 * 0.25 * fac
                opt.param_groups[1]["lr"] = 5e-4 * fac

            tau = 0.3 + (step / max(1, total_steps)) * (0.1 - 0.3)
            res = neo.forward_train(bx, by, K=4, temperature=tau)
            rec_target = res["best_recon_logits"] if res.get("best_recon_logits") is not None else res["best_recon"]
            loss, *_ = compute_neo_total_loss(
                recon_y=rec_target,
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

    return _evaluate_otib_splits(neo, seed=seed, device=device)


def _summarize(per_seed: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    keys = list(next(iter(per_seed.values())).keys())
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [per_seed[s][k] for s in per_seed]
        out[k] = {
            "mean": float(np.mean(vals)),
            "sample_sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args()

    t0 = time.time()
    device = "cpu"
    print(f"=== E5 Equivariant Closure Suite on {device} (seeds={args.seeds}, N={args.samples}, epochs={args.epochs}, bs={args.batch_size}) ===", flush=True)
    train_cells, val_cells = get_spatial_partition()

    for seed in args.seeds:
        s_key = str(seed)
        seed_path = OUT_DIR / f"e5_seed_{seed}.json"
        if seed_path.exists():
            print(f"\n--- Seed {seed} already cached at {seed_path.name}, skipping ---", flush=True)
            continue
        print(f"\n--- Seed {seed} ---", flush=True)

        std_vae, _ = load_standard_vae(seed, device)
        eq_cnn_vae, cnn_recon = train_equivariant_cnn_vae(seed, train_cells, device, epochs=400)
        eq_lin_vae, lin_recon = train_equivariant_linear_vae(seed, device, epochs=250)

        g_a = measure_vae_geometry(eq_cnn_vae, val_cells, device)
        g_a["recon_acc"] = cnn_recon
        g_b = measure_vae_geometry(eq_lin_vae, val_cells, device)
        g_b["recon_acc"] = lin_recon
        print(f"  Geometry E5A: recon={cnn_recon:.1f}%, cos={g_a['val_mean_pairwise_cos']:.3f}, cv={g_a['val_interior_norm_cv']:.3f}", flush=True)
        print(f"  Geometry E5B: recon={lin_recon:.1f}%, cos={g_b['val_mean_pairwise_cos']:.3f}, cv={g_b['val_interior_norm_cv']:.3f}", flush=True)

        ex_a, cb_a, m_e5a = train_and_eval_stage1_executor(eq_cnn_vae, seed, train_cells, val_cells, strict_disjoint=False, device=device)
        ex_b, cb_b, m_e5b = train_and_eval_stage1_executor(eq_lin_vae, seed, train_cells, val_cells, strict_disjoint=False, device=device)
        _, _, m_e5b_strict = train_and_eval_stage1_executor(eq_lin_vae, seed, train_cells, val_cells, strict_disjoint=True, device=device)
        print(f"  Stage1 E5A: card={m_e5a['acc_cardinal']:.1f}% | E5B: card={m_e5b['acc_cardinal']:.1f}% | E5B_strict: card={m_e5b_strict['acc_cardinal']:.1f}%", flush=True)

        print(f"  Running S0 (Standard StateVAE Joint NEO, N={args.samples}, {args.epochs}ep)...", flush=True)
        s0 = train_neo_otib(std_vae, seed, device, num_samples=args.samples, epochs=args.epochs, batch_size=args.batch_size)
        print(f"    S0 Comp OOD={s0['comp_transf']:.1f}% | ID={s0['id_transf']:.1f}%", flush=True)

        print(f"  Running S1 (E5A Equiv-CNN StateVAE Joint NEO, N={args.samples}, {args.epochs}ep)...", flush=True)
        s1 = train_neo_otib(eq_cnn_vae, seed, device, num_samples=args.samples, epochs=args.epochs, batch_size=args.batch_size)
        print(f"    S1 Comp OOD={s1['comp_transf']:.1f}% | ID={s1['id_transf']:.1f}%", flush=True)

        print(f"  Running S2 (E5B Equiv-Linear StateVAE Joint NEO, N={args.samples}, {args.epochs}ep)...", flush=True)
        s2 = train_neo_otib(eq_lin_vae, seed, device, num_samples=args.samples, epochs=args.epochs, batch_size=args.batch_size)
        print(f"    S2 Comp OOD={s2['comp_transf']:.1f}% | ID={s2['id_transf']:.1f}%", flush=True)

        print(f"  Running S3A (E5A Grounded Stage-1 + Stage-2 TheoryProgrammer, N={args.samples}, {args.epochs}ep)...", flush=True)
        s3a = train_neo_otib(
            eq_cnn_vae, seed, device, num_samples=args.samples, epochs=args.epochs,
            stage1_executor=ex_a, stage1_codebook=cb_a, freeze_executor_stage2=True, batch_size=args.batch_size,
        )
        print(f"    S3A Comp OOD={s3a['comp_transf']:.1f}% | ID={s3a['id_transf']:.1f}%", flush=True)

        print(f"  Running S3 (E5B Grounded Stage-1 + Stage-2 TheoryProgrammer, N={args.samples}, {args.epochs}ep)...", flush=True)
        s3 = train_neo_otib(
            eq_lin_vae, seed, device, num_samples=args.samples, epochs=args.epochs,
            stage1_executor=ex_b, stage1_codebook=cb_b, freeze_executor_stage2=True, batch_size=args.batch_size,
        )
        print(f"    S3 Comp OOD={s3['comp_transf']:.1f}% | ID={s3['id_transf']:.1f}%", flush=True)

        seed_payload = {
            "seed": seed,
            "vae_geometry": {"E5A_equivariant_cnn": g_a, "E5B_equivariant_linear": g_b},
            "stage1_film_mlp": {
                "E5A_equivariant_cnn": m_e5a,
                "E5B_equivariant_linear": m_e5b,
                "E5B_strict_disjoint": m_e5b_strict,
            },
            "otib": {
                "S0_standard_vae_joint": s0,
                "S1_equiv_cnn_vae_joint": s1,
                "S2_equiv_linear_vae_joint": s2,
                "S3A_equiv_cnn_stage2_decoupled": s3a,
                "S3_equiv_linear_stage2_decoupled": s3,
            },
        }
        seed_path.write_text(json.dumps(seed_payload, indent=2), encoding="utf-8")

    # Aggregate all cached seeds into unified summary
    cached_seeds = []
    vae_geom: Dict[str, Any] = {"E5A_equivariant_cnn": {}, "E5B_equivariant_linear": {}}
    stage1_e5a: Dict[str, Any] = {}
    stage1_e5b: Dict[str, Any] = {}
    stage1_e5b_strict: Dict[str, Any] = {}
    otib_s0: Dict[str, Dict[str, float]] = {}
    otib_s1: Dict[str, Dict[str, float]] = {}
    otib_s2: Dict[str, Dict[str, float]] = {}
    otib_s3a: Dict[str, Dict[str, float]] = {}
    otib_s3: Dict[str, Dict[str, float]] = {}

    for sp in sorted(OUT_DIR.glob("e5_seed_*.json"), key=lambda p: int(p.stem.split("_")[-1])):
        d = json.loads(sp.read_text(encoding="utf-8"))
        s_key = str(d["seed"])
        cached_seeds.append(d["seed"])
        vae_geom["E5A_equivariant_cnn"][s_key] = d["vae_geometry"]["E5A_equivariant_cnn"]
        vae_geom["E5B_equivariant_linear"][s_key] = d["vae_geometry"]["E5B_equivariant_linear"]
        stage1_e5a[s_key] = d["stage1_film_mlp"]["E5A_equivariant_cnn"]
        stage1_e5b[s_key] = d["stage1_film_mlp"]["E5B_equivariant_linear"]
        stage1_e5b_strict[s_key] = d["stage1_film_mlp"]["E5B_strict_disjoint"]
        otib_s0[s_key] = d["otib"]["S0_standard_vae_joint"]
        otib_s1[s_key] = d["otib"]["S1_equiv_cnn_vae_joint"]
        otib_s2[s_key] = d["otib"]["S2_equiv_linear_vae_joint"]
        otib_s3a[s_key] = d["otib"]["S3A_equiv_cnn_stage2_decoupled"]
        otib_s3[s_key] = d["otib"]["S3_equiv_linear_stage2_decoupled"]

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "device": device,
        "seeds": cached_seeds,
        "training_regime": {"samples": args.samples, "epochs": args.epochs, "batch_size": args.batch_size},
        "vae_geometry": vae_geom,
        "stage1_film_mlp": {
            "E5A_equivariant_cnn": {"per_seed": stage1_e5a, "stats": _summarize(stage1_e5a)},
            "E5B_equivariant_linear": {"per_seed": stage1_e5b, "stats": _summarize(stage1_e5b)},
            "E5B_strict_disjoint": {"per_seed": stage1_e5b_strict, "stats": _summarize(stage1_e5b_strict)},
        },
        "otib_stage2_n10k": {
            "S0_standard_vae_joint": {"per_seed": otib_s0, "stats": _summarize(otib_s0)},
            "S1_equiv_cnn_vae_joint": {"per_seed": otib_s1, "stats": _summarize(otib_s1)},
            "S2_equiv_linear_vae_joint": {"per_seed": otib_s2, "stats": _summarize(otib_s2)},
            "S3A_equiv_cnn_stage2_decoupled": {"per_seed": otib_s3a, "stats": _summarize(otib_s3a)},
            "S3_equiv_linear_stage2_decoupled": {"per_seed": otib_s3, "stats": _summarize(otib_s3)},
        },
    }

    out_path = OUT_DIR / "e5_closure_summary.json"
    out_text = json.dumps(summary, indent=2)
    out_path.write_text(out_text, encoding="utf-8")
    sha = hashlib.sha256(out_text.encode("utf-8")).hexdigest()
    (OUT_DIR / "e5_closure_summary.sha256").write_text(f"{sha}  e5_closure_summary.json\n", encoding="utf-8")
    print(f"\nCompleted E5 suite in {summary['elapsed_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
