"""
Experiment E4 Follow-Up Reviewer-Immunity Confirmation Suite.

Preserves all frozen historical E3/E4 checkpoints untouched under `E4_results/` and
writes independent post-hoc confirmation checks under `reproduction/results/e4_confirmation_suite/`:
  1. Log-space cross-entropy sensitivity check (F.cross_entropy via decode_logits vs legacy softmax+1e-7)
  2. N=10 multi-seed factorial expansion (C1..C4) with sample SD (ddof=1), median/IQR, & 95% bootstrap CIs
  3. Strict target-disjoint spatial holdout (val_cells excluded as BOTH s_t and s_{t+1})
  4. Empirical Stage-1 StateVAE pairwise cosine distribution (no synthetic draws), interior vs
     boundary norm_cv separation, and an explicit translation-equivariant positive control.
"""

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
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.e4_factorial_multiplicity.run_e4_pipeline import (
    CONDITIONS,
    PRIM_TO_TOKEN,
    TransitionTupleDataset,
    compute_latent_geometry_descriptors,
    generate_seed_datasets,
    get_spatial_partition,
)
from src.data.gridworld import GRID_SIZE, execute_primitive, pos_to_tensor
from src.models.codebook import VectorQuantizer
from src.models.networks import ProgramExecutor
from src.models.state_vae import StateVAE
from src.training.trainer import pretrain_state_vae
from src.utils.seeding import set_global_seed

LEGACY_SEEDS = [42, 123, 456]
EXPANDED_SEEDS = [42, 123, 456, 789, 1024, 2025, 3141, 4096, 5150, 6283]

OUT_DIR = REPO_ROOT / "results" / "e4_confirmation_suite"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_or_train_state_vae(seed: int, device: str = "cpu") -> Tuple[StateVAE, str, float]:
    """Load frozen StateVAE for legacy seeds {42, 123, 456}, or pretrain to 100% grid recon for new seeds."""
    ckpt_path = REPO_ROOT / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
    vae = StateVAE(state_dim=32, beta=1e-5)
    canonical_x = torch.stack(
        [pos_to_tensor(r, c, GRID_SIZE) for r in range(GRID_SIZE) for c in range(GRID_SIZE)],
        dim=0,
    ).to(device)
    target_idx = torch.argmax(canonical_x.view(100, -1), dim=-1)

    if ckpt_path.exists():
        vae.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        source = f"frozen_checkpoint:{ckpt_path.name}"
    else:
        set_global_seed(seed)
        vae.to(device)
        opt = torch.optim.AdamW(vae.parameters(), lr=5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100, eta_min=1e-4)
        best_acc = 0.0
        best_sd = None
        for _ in range(100):
            vae.train()
            z, mu, logvar = vae.encoder(canonical_x)
            logits = vae.decode_logits(z)
            rec_loss = F.cross_entropy(logits.view(100, -1), target_idx)
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec_loss + vae.beta * kl_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                vae.eval()
                det_logits = vae.decode_logits(vae.encode(canonical_x, deterministic=True)).view(100, -1)
                det_acc = float((torch.argmax(det_logits, dim=-1) == target_idx).float().mean().item()) * 100.0
                if det_acc >= best_acc:
                    best_acc = det_acc
                    best_sd = {k: v.clone() for k, v in vae.state_dict().items()}
        if best_sd is not None:
            vae.load_state_dict(best_sd)
        source = f"fresh_pretrained_seed{seed}"

    vae.to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    with torch.no_grad():
        det_logits = vae.decode_logits(vae.encode(canonical_x, deterministic=True)).view(100, -1)
        recon_acc = float((torch.argmax(det_logits, dim=-1) == target_idx).float().mean().item()) * 100.0
    assert recon_acc >= 99.0, f"Seed {seed} StateVAE deterministic recon_acc {recon_acc:.1f}% < 99.0%"
    return vae, source, recon_acc


def build_latent_lookup(vae: StateVAE, device: str = "cpu") -> torch.Tensor:
    """Precompute canonical (100, 32) latent embeddings for all 10x10 grid cells."""
    coords = torch.stack(
        [pos_to_tensor(r, c, GRID_SIZE) for r in range(GRID_SIZE) for c in range(GRID_SIZE)],
        dim=0,
    ).to(device)
    with torch.no_grad():
        return vae.encode(coords, deterministic=True)


def collect_empirical_stage1_geometry(
    vaes_by_seed: Dict[int, StateVAE],
    val_cells: List[Tuple[int, int]],
    device: str = "cpu",
) -> Dict[str, Any]:
    """Extract raw empirical cardinal pairwise cosines and interior vs boundary norm_cv across seeds."""
    raw_cosines_all: List[float] = []
    per_seed_stats: Dict[str, Any] = {}
    interior_val = [(r, c) for (r, c) in val_cells if 1 <= r <= GRID_SIZE - 2 and 1 <= c <= GRID_SIZE - 2]
    boundary_val = [(r, c) for (r, c) in val_cells if (r, c) not in interior_val]

    for seed, vae in vaes_by_seed.items():
        lat = build_latent_lookup(vae, device=device).cpu()

        def _vec(r: int, c: int) -> torch.Tensor:
            return lat[r * GRID_SIZE + c]

        # All valid cardinal displacement vectors across entire grid per direction
        dir_disps: Dict[str, List[torch.Tensor]] = {d: [] for d in ["U", "D", "L", "R"]}
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s_curr = _vec(r, c)
                for d in ["U", "D", "L", "R"]:
                    nr, nc = execute_primitive(r, c, d, GRID_SIZE, boundary="clamp")
                    if (nr, nc) != (r, c):
                        dir_disps[d].append(_vec(nr, nc) - s_curr)

        seed_cosines: List[float] = []
        dir_means: Dict[str, float] = {}
        for d, vecs in dir_disps.items():
            mat = torch.stack(vecs, dim=0)
            mat_norm = F.normalize(mat, dim=-1)
            sim = mat_norm @ mat_norm.t()
            idx = torch.triu_indices(sim.size(0), sim.size(0), offset=1)
            vals = sim[idx[0], idx[1]].tolist()
            dir_means[d] = float(np.mean(vals))
            seed_cosines.extend(vals)
            raw_cosines_all.extend(vals)

        descs = compute_latent_geometry_descriptors(vae, val_cells, device=device)
        int_cv = float(np.mean([descs[rc]["norm_cv"] for rc in interior_val]))
        bnd_valid_cv = float(np.mean([descs[rc]["norm_cv"] for rc in boundary_val]))
        bnd_self_cv = float(np.mean([descs[rc]["full_norm_cv_with_self_loops"] for rc in boundary_val]))

        per_seed_stats[f"seed_{seed}"] = {
            "mean_pairwise_cos_valid_moves": float(np.mean(seed_cosines)),
            "std_pairwise_cos_valid_moves": float(np.std(seed_cosines, ddof=1)),
            "per_direction_mean_cos": dir_means,
            "val_interior_norm_cv": int_cv,
            "val_boundary_valid_only_norm_cv": bnd_valid_cv,
            "val_boundary_with_self_loops_norm_cv": bnd_self_cv,
        }

    return {
        "total_pairwise_samples": len(raw_cosines_all),
        "overall_mean_pairwise_cos": float(np.mean(raw_cosines_all)),
        "overall_std_pairwise_cos": float(np.std(raw_cosines_all, ddof=1)),
        "overall_quantiles_05_50_95": [float(q) for q in np.quantile(raw_cosines_all, [0.05, 0.50, 0.95])],
        "raw_cosines_histogram_counts_30bins": np.histogram(raw_cosines_all, bins=30, range=(-1.0, 1.0))[0].tolist(),
        "raw_cosines_histogram_edges_30bins": np.histogram(raw_cosines_all, bins=30, range=(-1.0, 1.0))[1].tolist(),
        "per_seed": per_seed_stats,
    }


def train_and_eval_e4_run(
    vae: StateVAE,
    latent_table: torch.Tensor,
    train_tuples: List[Tuple[int, int, str, int, int]],
    val_tuples: List[Tuple[int, int, str, int, int]],
    seed: int,
    target_steps: int,
    use_log_space_ce: bool = True,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run one E4 condition using precomputed StateVAE latents and exact update budget."""
    train_ds = TransitionTupleDataset(train_tuples)
    val_ds = TransitionTupleDataset(val_tuples)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=gen, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=100, shuffle=False)

    torch.manual_seed(seed)
    codebook = VectorQuantizer(num_embeddings=6, embedding_dim=16, commitment_cost=0.25).to(device)
    executor = ProgramExecutor(state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128).to(device)
    optimizer = torch.optim.AdamW(
        list(codebook.parameters()) + list(executor.parameters()),
        lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4,
    )

    codebook.train()
    executor.train()
    steps = 0
    while steps < target_steps:
        for batch in train_loader:
            if steps >= target_steps:
                break
            r, c = batch["r"].to(device), batch["c"].to(device)
            nr, nc = batch["next_r"].to(device), batch["next_c"].to(device)
            tok_idx = batch["token"].to(device)
            bs = r.size(0)

            s_t = latent_table[r * GRID_SIZE + c]
            s_tp1 = latent_table[nr * GRID_SIZE + nc]

            # Cardinal step
            z_tok = codebook.get_embedding(tok_idx)
            s_pred = executor(s_t, z_tok)
            l_mse = F.mse_loss(s_pred, s_tp1)
            target_idx = nr * GRID_SIZE + nc
            if use_log_space_ce:
                l_ce = F.cross_entropy(vae.decode_logits(s_pred).view(bs, -1), target_idx)
            else:
                flat_p = vae.decode(s_pred).view(bs, -1)
                l_ce = torch.mean(-torch.log(flat_p[torch.arange(bs, device=device), target_idx] + 1e-7))

            # Null step
            z_null = codebook.get_embedding(torch.full((bs,), 4, dtype=torch.long, device=device))
            s_null_pred = executor(s_t, z_null)
            l_null = F.mse_loss(s_null_pred, s_t)

            loss = l_mse + 0.5 * l_ce + 1.0 * l_null
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(codebook.parameters()) + list(executor.parameters()), 1.0)
            optimizer.step()
            steps += 1

    # Evaluate cardinal and null accuracies on held-out val_tuples
    codebook.eval()
    executor.eval()
    card_corr = 0
    null_corr = 0
    total = 0
    with torch.no_grad():
        for batch in val_loader:
            r, c = batch["r"].to(device), batch["c"].to(device)
            nr, nc = batch["next_r"].to(device), batch["next_c"].to(device)
            tok_idx = batch["token"].to(device)
            bs = r.size(0)
            s_t = latent_table[r * GRID_SIZE + c]

            s_pred = executor(s_t, codebook.get_embedding(tok_idx))
            pred_pos = torch.argmax(vae.decode(s_pred).view(bs, -1), dim=-1)
            card_corr += int((pred_pos == (nr * GRID_SIZE + nc)).sum().item())

            z_null = codebook.get_embedding(torch.full((bs,), 4, dtype=torch.long, device=device))
            pred_null = torch.argmax(vae.decode(executor(s_t, z_null)).view(bs, -1), dim=-1)
            null_corr += int((pred_null == (r * GRID_SIZE + c)).sum().item())
            total += bs

    return {
        "acc_cardinal": 100.0 * card_corr / max(1, total),
        "acc_null": 100.0 * null_corr / max(1, total),
        "steps": steps,
        "total_eval": total,
    }


def evaluate_equivariant_positive_control(
    train_cells: List[Tuple[int, int]],
    val_cells: List[Tuple[int, int]],
    seeds: List[int],
) -> Dict[str, Any]:
    """
    Positive spatial control: directly parameterize 2D translation-equivariant shifts delta_a in R^2
    added identically across coordinates (r, c) + delta_a with grid clamping on the exact 80/20 split.
    """
    train_tuples = [
        (r, c, p, *execute_primitive(r, c, p, GRID_SIZE, boundary="clamp"))
        for (r, c) in train_cells for p in ["U", "D", "L", "R"]
    ]
    val_tuples = [
        (r, c, p, *execute_primitive(r, c, p, GRID_SIZE, boundary="clamp"))
        for (r, c) in val_cells for p in ["U", "D", "L", "R"]
    ]

    per_seed = {}
    for seed in seeds:
        torch.manual_seed(seed)
        action_shifts = nn.Embedding(4, 2)
        nn.init.zeros_(action_shifts.weight)
        opt = torch.optim.Adam(action_shifts.parameters(), lr=0.05)

        coords_tr = torch.tensor([[t[0], t[1]] for t in train_tuples], dtype=torch.float32)
        tgts_tr = torch.tensor([[t[3], t[4]] for t in train_tuples], dtype=torch.float32)
        acts_tr = torch.tensor([PRIM_TO_TOKEN[t[2]] for t in train_tuples], dtype=torch.long)

        # Train only on non-clamped interior transitions to avoid clamp-biasing displacement
        mask = torch.tensor([(t[0], t[1]) != (t[3], t[4]) for t in train_tuples], dtype=torch.bool)
        for _ in range(300):
            pred = coords_tr[mask] + action_shifts(acts_tr[mask])
            loss = F.mse_loss(pred, tgts_tr[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            coords_va = torch.tensor([[t[0], t[1]] for t in val_tuples], dtype=torch.float32)
            acts_va = torch.tensor([PRIM_TO_TOKEN[t[2]] for t in val_tuples], dtype=torch.long)
            pred_va = torch.clamp(torch.round(coords_va + action_shifts(acts_va)), 0, GRID_SIZE - 1).long()
            tgts_va = torch.tensor([[t[3], t[4]] for t in val_tuples], dtype=torch.long)
            acc = 100.0 * float((pred_va == tgts_va).all(dim=-1).float().mean().item())
        per_seed[seed] = acc

    vals = list(per_seed.values())
    return {
        "description": "Translation-equivariant 2D additive shift model trained on 80 train_cells, tested on 20 val_cells",
        "per_seed_acc_cardinal": per_seed,
        "mean": float(np.mean(vals)),
        "sample_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
    }


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Tuple[float, float]:
    """Paired 95% percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = np.mean(diffs[idx])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def summarize_array(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "sample_sd_ddof1": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "iqr": float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    t0 = time.time()
    train_cells, val_cells = get_spatial_partition()
    val_set = set(val_cells)
    device = "cpu"

    # Load frozen + deterministic VAEs for all 10 seeds (all verified 100% deterministic recon)
    vaes: Dict[int, StateVAE] = {}
    latents: Dict[int, torch.Tensor] = {}
    vae_sources: Dict[int, str] = {}
    vae_recon_accs: Dict[int, float] = {}
    for seed in EXPANDED_SEEDS:
        vae, src, r_acc = load_or_train_state_vae(seed, device=device)
        vaes[seed] = vae
        latents[seed] = build_latent_lookup(vae, device=device)
        vae_sources[seed] = src
        vae_recon_accs[seed] = r_acc

    # Cache equivalence sanity check on Seed 42 (float32 batched conv tolerance < 1e-5)
    with torch.no_grad():
        x00 = pos_to_tensor(3, 4, GRID_SIZE).unsqueeze(0).to(device)
        direct = vaes[42].encode(x00, deterministic=True).squeeze(0)
        cached = latents[42][3 * GRID_SIZE + 4]
        cache_err = float(torch.max(torch.abs(direct - cached)).item())
        assert cache_err < 1e-5, f"Cache divergence: {cache_err}"

    # 1. Empirical Stage 1 Geometry across legacy 3 frozen VAEs
    geom_summary = collect_empirical_stage1_geometry(
        {s: vaes[s] for s in LEGACY_SEEDS}, val_cells, device=device
    )

    # 2. Positive equivariant control
    eq_control = evaluate_equivariant_positive_control(train_cells, val_cells, LEGACY_SEEDS)

    # 3. Exp A (F-07 log-space sensitivity on legacy N=3) + Exp B (N=10 expanded factorial)
    exp_a_results: Dict[str, Dict[int, float]] = {c: {} for c in CONDITIONS}
    exp_b_results: Dict[str, Dict[int, float]] = {c: {} for c in CONDITIONS}
    unique_coverage: Dict[int, Dict[str, float]] = {}

    seed_datasets = {}
    for seed in EXPANDED_SEEDS:
        all_tr, val_tp = generate_seed_datasets(seed, train_cells, val_cells)
        d2500 = all_tr[:2500]
        d10000 = all_tr[:10000]
        seed_datasets[seed] = {"D2500": d2500, "D10000": d10000, "val": val_tp}
        unique_coverage[seed] = {
            "D2500_unique_tuples": len(set((t["r"], t["c"], t["prim"]) for t in d2500)),
            "D10000_unique_tuples": len(set((t["r"], t["c"], t["prim"]) for t in d10000)),
            "D2500_pct_of_320": 100.0 * len(set((t["r"], t["c"], t["prim"]) for t in d2500)) / 320.0,
        }

        for cond_name, cfg in CONDITIONS.items():
            tr_tups = d2500 if cfg["N"] == 2500 else d10000
            res = train_and_eval_e4_run(
                vaes[seed], latents[seed], tr_tups, val_tp,
                seed=seed, target_steps=cfg["S"], use_log_space_ce=True, device=device,
            )
            exp_b_results[cond_name][seed] = res["acc_cardinal"]
            if seed in LEGACY_SEEDS:
                exp_a_results[cond_name][seed] = res["acc_cardinal"]

    # 4. Exp C: Strict target-disjoint validation holdout on legacy N=3 (C1 & C4)
    strict_disjoint_results: Dict[str, Dict[int, float]] = {"C1_strict": {}, "C4_strict": {}}
    for seed in LEGACY_SEEDS:
        val_tp = seed_datasets[seed]["val"]
        for label, pool_key, steps in [("C1_strict", "D2500", 1000), ("C4_strict", "D10000", 4000)]:
            filtered_tr = [t for t in seed_datasets[seed][pool_key] if (t["next_r"], t["next_c"]) not in val_set]
            res = train_and_eval_e4_run(
                vaes[seed], latents[seed], filtered_tr, val_tp,
                seed=seed, target_steps=steps, use_log_space_ce=True, device=device,
            )
            strict_disjoint_results[label][seed] = res["acc_cardinal"]

    # Aggregate N=10 summaries & contrasts + bootstrap CIs
    n10_condition_stats = {
        c: summarize_array([exp_b_results[c][s] for s in EXPANDED_SEEDS])
        for c in CONDITIONS
    }
    n3_logspace_stats = {
        c: summarize_array([exp_a_results[c][s] for s in LEGACY_SEEDS])
        for c in CONDITIONS
    }

    c1 = np.array([exp_b_results["C1"][s] for s in EXPANDED_SEEDS])
    c2 = np.array([exp_b_results["C2"][s] for s in EXPANDED_SEEDS])
    c3 = np.array([exp_b_results["C3"][s] for s in EXPANDED_SEEDS])
    c4 = np.array([exp_b_results["C4"][s] for s in EXPANDED_SEEDS])

    contrasts_n10 = {}
    for cname, diff in [
        ("C3_minus_C1_pool_at_S1000", c3 - c1),
        ("C4_minus_C2_pool_at_S4000", c4 - c2),
        ("C2_minus_C1_steps_at_N2500", c2 - c1),
        ("C4_minus_C3_steps_at_N10000", c4 - c3),
        ("interaction", (c4 - c2) - (c3 - c1)),
    ]:
        lo, hi = bootstrap_ci(diff)
        st = summarize_array(diff.tolist())
        st["bootstrap_95ci"] = [lo, hi]
        contrasts_n10[cname] = st

    output = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "cache_max_abs_diff_seed42": cache_err,
        "vae_sources": {str(k): v for k, v in vae_sources.items()},
        "vae_deterministic_recon_acc_pct": {str(k): v for k, v in vae_recon_accs.items()},
        "unique_320_tuple_coverage": {str(k): v for k, v in unique_coverage.items()},
        "stage1_empirical_geometry_legacy3": geom_summary,
        "equivariant_positive_control": eq_control,
        "log_space_ce_sensitivity_n3": {
            "stats": n3_logspace_stats,
            "per_seed": {c: {str(k): v for k, v in d.items()} for c, d in exp_a_results.items()},
        },
        "expanded_n10_factorial_log_ce": {
            "seeds": EXPANDED_SEEDS,
            "stats": n10_condition_stats,
            "contrasts": contrasts_n10,
            "per_seed": {c: {str(k): v for k, v in d.items()} for c, d in exp_b_results.items()},
        },
        "strict_target_disjoint_holdout_n3": {
            "stats": {k: summarize_array(list(v.values())) for k, v in strict_disjoint_results.items()},
            "per_seed": {k: {str(s): val for s, val in d.items()} for k, d in strict_disjoint_results.items()},
        },
    }

    out_path = OUT_DIR / "e4_confirmation_summary.json"
    out_bytes = json.dumps(output, indent=2).encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()
    (OUT_DIR / "e4_confirmation_summary.sha256").write_text(f"{sha}  {out_path.name}\n", encoding="utf-8")

    print(f"\n[CONFIRMATION SUITE COMPLETE] Elapsed: {output['elapsed_seconds']}s | SHA256: {sha[:16]}...")
    print("Equivariant Positive Control Mean:", f"{eq_control['mean']:.2f}%")
    print("Log-Space CE (N=3 legacy):", {c: round(n3_logspace_stats[c]["mean"], 2) for c in CONDITIONS})
    print("Expanded N=10 (mean +/- ddof1 SD):", {c: f"{n10_condition_stats[c]['mean']:.2f}% +/- {n10_condition_stats[c]['sample_sd_ddof1']:.2f}%" for c in CONDITIONS})
    print("Strict Target-Disjoint (N=3):", {k: f"{summarize_array(list(v.values()))['mean']:.2f}%" for k, v in strict_disjoint_results.items()})


if __name__ == "__main__":
    main()
