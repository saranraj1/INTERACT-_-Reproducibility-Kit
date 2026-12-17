"""
Experiment E4 v1.2 — Authoritative Controlled Execution Pipeline.
Governance Authority: Human Scientific Execution Authorization (2026-09-18 21:19 IST).
Frozen Pre-Registration: INTERACT-E4-PREREGISTRATION-V1.2-FROZEN

Implements the strictly frozen prospective specification:
- Hard Pre-Flight safety assertions, StateVAE hash verification, and model parameter verification
- Conditions: C1, C2, C3, C4 across seeds {42, 123, 456} (12 runs total)
- Factorial Matrix:
  * C1: N = 2,500, S = 1,000 steps (25.000 passes, 62,500 presentations)
  * C2: N = 2,500, S = 4,000 steps (100.000 passes, 250,000 presentations)
  * C3: N = 10,000, S = 1,000 steps (6.3694 passes, 63,712 presentations)
  * C4: N = 10,000, S = 4,000 steps (25.4777 passes, 254,800 presentations)
- Dataset Relationship: D2500 is exact prefix of D10000 (nested single RNG stream)
- Sampling: Uniform random sampling with replacement from 320-transition universe
- DataLoader: batch_size=64, shuffle=True, drop_last=False
- Step-counting semantics: authoritative termination by global optimizer update counter
- Optimizer: AdamW(lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)
- Loss weights: lambda_ce = 0.5, lambda_null = 1.0
- Evaluation: Primary endpoint = Held-out spatial cardinal transfer on 20 val cells (1,000 transitions)
- Secondary diagnostics: Null stability, latent MSE, delta MSE, target margin, directional accuracies,
  per-cell spatial accuracy, counterexample tracking, latent geometry correlations, and codebook metrics.
- Complete output isolation under: experiments/e4_factorial_multiplicity/
"""

import os
import sys
import json
import math
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.state_vae import StateVAE
from src.models.networks import ProgramExecutor
from src.models.codebook import VectorQuantizer
from src.data.gridworld import (
    GRID_SIZE, pos_to_tensor, execute_primitive
)

E4_RESULTS_DIR = Path(__file__).resolve().parent
CKPT_DIR = E4_RESULTS_DIR / "checkpoints"
LOG_DIR = E4_RESULTS_DIR / "logs"
RESULTS_DIR = E4_RESULTS_DIR / "results"
MANIFEST_DIR = E4_RESULTS_DIR / "manifests"

for d in [CKPT_DIR, LOG_DIR, RESULTS_DIR, MANIFEST_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456]
CONDITIONS = {
    'C1': {'N': 2500, 'S': 1000, 'expected_pres': 62500},
    'C2': {'N': 2500, 'S': 4000, 'expected_pres': 250000},
    'C3': {'N': 10000, 'S': 1000, 'expected_pres': 63712},
    'C4': {'N': 10000, 'S': 4000, 'expected_pres': 254800},
}
PRIM_TO_TOKEN = {'U': 0, 'D': 1, 'L': 2, 'R': 3}

EXPECTED_STATE_VAE_HASHES = {
    42: "66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14",
    123: "10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf",
    456: "dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4"
}
EXPECTED_NETWORKS_HASH = "4f4caa0387eb8813f9fa032ee81ce22299b21af7abeed96a6115ab1342ab578d"

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def hash_named_parameters(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

# -----------------------------------------------------------------------------
# 1. Environment & Pre-Flight Checks
# -----------------------------------------------------------------------------
def run_pre_flight_checks() -> Dict[str, Any]:
    print("=================================================================")
    print("E4 EXECUTION PRE-FLIGHT SAFETY AND INVARIANT CHECKS")
    print("=================================================================")
    report = {}

    # Check StateVAE checkpoints
    for seed in SEEDS:
        vae_p = REPO_ROOT / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
        assert vae_p.exists(), f"Missing StateVAE checkpoint: {vae_p}"
        actual_hash = sha256_file(vae_p)
        expected_hash = EXPECTED_STATE_VAE_HASHES[seed]
        assert actual_hash == expected_hash, f"StateVAE seed {seed} hash mismatch! {actual_hash} != {expected_hash}"
        report[f"state_vae_seed{seed}"] = actual_hash
        print(f"[PRE-FLIGHT PASS] StateVAE seed {seed}: {vae_p.name} verified (SHA: {actual_hash[:16]}...)")

    # Check network definitions file
    net_p = REPO_ROOT / "src" / "models" / "networks.py"
    actual_net_hash = sha256_file(net_p)
    assert actual_net_hash == EXPECTED_NETWORKS_HASH, f"networks.py hash mismatch: {actual_net_hash}"
    report["networks_py_hash"] = actual_net_hash
    print(f"[PRE-FLIGHT PASS] networks.py verified (SHA: {actual_net_hash[:16]}...)")

    # Check Model structural invariants
    for seed in SEEDS:
        torch.manual_seed(seed)
        cb = VectorQuantizer(num_embeddings=6, embedding_dim=16, commitment_cost=0.25)
        ex = ProgramExecutor(state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128)
        
        cb_params = list(cb.parameters())
        ex_params = list(ex.parameters())
        
        assert len(cb_params) == 1, f"Codebook tensor count != 1"
        assert sum(p.numel() for p in cb_params) == 96, f"Codebook scalar count != 96"
        assert len(ex_params) == 28, f"Executor tensor count != 28"
        assert sum(p.numel() for p in ex_params) == 56736, f"Executor scalar count != 56,736"
        
        cb_h = hash_named_parameters(cb)
        ex_h = hash_named_parameters(ex)
        report[f"init_codebook_hash_seed{seed}"] = cb_h
        report[f"init_executor_hash_seed{seed}"] = ex_h
        print(f"[PRE-FLIGHT PASS] Seed {seed} Architecture Invariant: Codebook 96 params, Executor 56,736 params (28 tensors)")

    print("=================================================================")
    print("ALL PRE-FLIGHT INVARIANTS CERTIFIED: AUTHORIZED TO PROCEED")
    print("=================================================================\n")
    return report

# -----------------------------------------------------------------------------
# 2. Spatial Partitioning & Dataset Construction
# -----------------------------------------------------------------------------
def get_spatial_partition() -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    train_cells = []
    val_cells = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if (r + c) % 5 == 0:
                val_cells.append((r, c))
            else:
                train_cells.append((r, c))
    assert len(train_cells) == 80, f"Expected 80 train cells, got {len(train_cells)}"
    assert len(val_cells) == 20, f"Expected 20 val cells, got {len(val_cells)}"
    return train_cells, val_cells

def generate_seed_datasets(seed: int, train_cells: List[Tuple[int, int]], val_cells: List[Tuple[int, int]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates train and validation samples for a seed.
    Enforces nested prefix preservation:
    10,000 train tuples are sampled from a single RNG stream (np.random.RandomState(seed)).
    The first 2,500 tuples form D_2500, and the full 10,000 tuples form D_10000.
    Validation dataset has 1,000 tuples sampled from val_cells using seed + 1000.
    """
    train_rng = np.random.RandomState(seed)
    all_train_tuples = []
    for _ in range(10000):
        r, c = train_cells[train_rng.randint(len(train_cells))]
        prim = train_rng.choice(['U', 'D', 'L', 'R'])
        next_r, next_c = execute_primitive(r, c, prim, GRID_SIZE, boundary='clamp')
        all_train_tuples.append({
            'r': r, 'c': c,
            'next_r': next_r, 'next_c': next_c,
            'prim': prim,
            'token': PRIM_TO_TOKEN[prim]
        })
    assert len(all_train_tuples) == 10000

    val_rng = np.random.RandomState(seed + 1000)
    val_tuples = []
    for _ in range(1000):
        r, c = val_cells[val_rng.randint(len(val_cells))]
        prim = val_rng.choice(['U', 'D', 'L', 'R'])
        next_r, next_c = execute_primitive(r, c, prim, GRID_SIZE, boundary='clamp')
        val_tuples.append({
            'r': r, 'c': c,
            'next_r': next_r, 'next_c': next_c,
            'prim': prim,
            'token': PRIM_TO_TOKEN[prim]
        })
    assert len(val_tuples) == 1000

    return all_train_tuples, val_tuples

class TransitionTupleDataset(Dataset):
    def __init__(self, samples: List[Dict[str, Any]]):
        super().__init__()
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x_t = pos_to_tensor(s['r'], s['c'])
        x_tp1 = pos_to_tensor(s['next_r'], s['next_c'])
        return {
            'x_t': x_t,
            'x_tp1': x_tp1,
            'token': s['token'],
            'r': s['r'], 'c': s['c'],
            'next_r': s['next_r'], 'next_c': s['next_c'],
            'target_idx': s['next_r'] * GRID_SIZE + s['next_c'],
            'curr_idx': s['r'] * GRID_SIZE + s['c']
        }

# -----------------------------------------------------------------------------
# 3. Latent Geometry Descriptors Pre-computation
# -----------------------------------------------------------------------------
def compute_latent_geometry_descriptors(vae: StateVAE, val_cells: List[Tuple[int, int]], device: str = "cpu") -> Dict[Tuple[int, int], Dict[str, float]]:
    """
    Computes the 6 frozen latent geometric descriptors for each validation cell:
    1. Displacement norm (||Delta s||)
    2. Norm CV (sigma / mu)
    3. Centroid distance (||s - s_bar||)
    4. Centroid cosine alignment
    5. Min neighbor separation
    6. Pairwise displacement cosine similarity
    """
    vae.eval()
    all_latents = {}
    with torch.no_grad():
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                x = pos_to_tensor(r, c).unsqueeze(0).to(device)
                s = vae.encode(x, deterministic=True).squeeze(0).cpu()
                all_latents[(r, c)] = s

    # Centroid of entire 100-cell space
    stacked_all = torch.stack(list(all_latents.values()))
    s_bar = stacked_all.mean(dim=0)
    s_bar_norm = torch.norm(s_bar).item()

    descriptors = {}
    for r, c in val_cells:
        s_curr = all_latents[(r, c)]
        s_curr_norm = torch.norm(s_curr).item()

        # Centroid distance & cosine alignment
        centroid_dist = torch.norm(s_curr - s_bar).item()
        centroid_cos = torch.dot(s_curr, s_bar).item() / (s_curr_norm * s_bar_norm + 1e-7)

        # Cardinal moves from (r, c): separate valid moves from boundary clamped self-loops
        disps = []
        disp_norms = []
        valid_disp_norms = []
        for prim in ['U', 'D', 'L', 'R']:
            nr, nc = execute_primitive(r, c, prim, GRID_SIZE, boundary='clamp')
            s_next = all_latents[(nr, nc)]
            disp = s_next - s_curr
            disps.append(disp)
            d_norm = torch.norm(disp).item()
            disp_norms.append(d_norm)
            if (nr, nc) != (r, c):
                valid_disp_norms.append(d_norm)

        mean_disp_norm = float(np.mean(valid_disp_norms)) if valid_disp_norms else 0.0
        std_disp_norm = float(np.std(valid_disp_norms)) if valid_disp_norms else 0.0
        norm_cv = std_disp_norm / (mean_disp_norm + 1e-7)
        full_norm_cv = float(np.std(disp_norms)) / (float(np.mean(disp_norms)) + 1e-7)

        min_neighbor_sep = float(np.min(valid_disp_norms)) if len(valid_disp_norms) > 0 else 0.0

        # Pairwise displacement cosine similarities
        cos_sims = []
        for i in range(len(disps)):
            for j in range(i + 1, len(disps)):
                norm_i = disp_norms[i]
                norm_j = disp_norms[j]
                if norm_i > 1e-7 and norm_j > 1e-7:
                    c_sim = torch.dot(disps[i], disps[j]).item() / (norm_i * norm_j)
                    cos_sims.append(c_sim)
        mean_pairwise_cos = float(np.mean(cos_sims)) if len(cos_sims) > 0 else 0.0

        descriptors[(r, c)] = {
            'disp_norm': mean_disp_norm,
            'norm_cv': norm_cv,
            'full_norm_cv_with_self_loops': full_norm_cv,
            'centroid_dist': centroid_dist,
            'centroid_cos': centroid_cos,
            'min_neighbor_sep': min_neighbor_sep,
            'pairwise_cos': mean_pairwise_cos
        }

    return descriptors

# -----------------------------------------------------------------------------
# 4. Evaluation Function (Primary Endpoint + Secondary Diagnostics)
# -----------------------------------------------------------------------------
def evaluate_condition_run(
    codebook: VectorQuantizer,
    executor: ProgramExecutor,
    vae: StateVAE,
    val_loader: DataLoader,
    latent_descriptors: Dict[Tuple[int, int], Dict[str, float]],
    device: str = "cpu"
) -> Dict[str, Any]:
    codebook.eval()
    executor.eval()
    vae.eval()

    total_samples = 0
    cardinal_correct = 0
    null_correct = 0

    per_cell_total = {}
    per_cell_correct = {}
    directional_total = {'U': 0, 'D': 0, 'L': 0, 'R': 0}
    directional_correct = {'U': 0, 'D': 0, 'L': 0, 'R': 0}
    TOKEN_TO_PRIM = {0: 'U', 1: 'D', 2: 'L', 3: 'R'}

    latent_mses = []
    correct_latent_mses = []
    incorrect_latent_mses = []
    margins = []

    with torch.no_grad():
        for batch in val_loader:
            x_t = batch['x_t'].to(device)
            x_tp1 = batch['x_tp1'].to(device)
            target_idx = batch['target_idx'].to(device)
            curr_idx = batch['curr_idx'].to(device)
            token = batch['token'].to(device)
            rs = batch['r'].tolist()
            cs = batch['c'].tolist()
            tokens_list = token.tolist()
            B = x_t.size(0)
            total_samples += B

            # Encode states
            s_t = vae.encode(x_t, deterministic=True)
            s_tp1_gt = vae.encode(x_tp1, deterministic=True)

            # Cardinal prediction
            z_card = codebook.get_embedding(token)
            s_pred = executor(s_t, z_card)
            
            # Latent MSE per trial
            trial_mse = torch.mean((s_pred - s_tp1_gt) ** 2, dim=-1)
            latent_mses.extend(trial_mse.cpu().tolist())

            # Spatial decoding
            y_hat = vae.decode(s_pred).view(B, -1)
            pred_idx = torch.argmax(y_hat, dim=-1)
            is_correct = (pred_idx == target_idx)
            cardinal_correct += is_correct.sum().item()

            # Decoder Target Margin: y_hat[target] - max_{j != target} y_hat[j]
            for b in range(B):
                t_idx = target_idx[b].item()
                t_val = y_hat[b, t_idx].item()
                other_max = torch.cat([y_hat[b, :t_idx], y_hat[b, t_idx+1:]]).max().item() if t_idx < 99 else y_hat[b, :t_idx].max().item()
                margins.append(t_val - other_max)

                # Error latent gap breakdown
                if is_correct[b].item():
                    correct_latent_mses.append(trial_mse[b].item())
                else:
                    incorrect_latent_mses.append(trial_mse[b].item())

                # Per-cell stats
                cell = (rs[b], cs[b])
                per_cell_total[cell] = per_cell_total.get(cell, 0) + 1
                if is_correct[b].item():
                    per_cell_correct[cell] = per_cell_correct.get(cell, 0) + 1

                # Directional stats
                prim = TOKEN_TO_PRIM.get(tokens_list[b])
                if prim:
                    directional_total[prim] += 1
                    if is_correct[b].item():
                        directional_correct[prim] += 1

            # Null stability (tested for both z4 and z5)
            for null_t in [4, 5]:
                null_tokens = torch.full((B,), null_t, dtype=torch.long, device=device)
                z_null = codebook.get_embedding(null_tokens)
                s_null_pred = executor(s_t, z_null)
                pred_null_idx = torch.argmax(vae.decode(s_null_pred).view(B, -1), dim=-1)
                null_correct += (pred_null_idx == curr_idx).sum().item()

    # Accuracies
    acc_cardinal = (cardinal_correct / total_samples) * 100.0
    acc_null = (null_correct / (total_samples * 2)) * 100.0

    # Latent MSE & Error Gap
    mean_latent_mse = float(np.mean(latent_mses))
    mean_correct_mse = float(np.mean(correct_latent_mses)) if correct_latent_mses else 0.0
    mean_incorrect_mse = float(np.mean(incorrect_latent_mses)) if incorrect_latent_mses else 0.0
    delta_mse = mean_incorrect_mse - mean_correct_mse
    mean_margin = float(np.mean(margins))

    # Directional Accuracies
    dir_acc = {}
    for p in ['U', 'D', 'L', 'R']:
        tot = directional_total[p]
        dir_acc[p] = (directional_correct[p] / tot * 100.0) if tot > 0 else 0.0

    vertical_mean = (dir_acc['U'] + dir_acc['D']) / 2.0
    horizontal_mean = (dir_acc['L'] + dir_acc['R']) / 2.0
    directional_gap = horizontal_mean - vertical_mean

    # Per-cell Accuracies
    per_cell_acc = {}
    for cell, tot in per_cell_total.items():
        corr = per_cell_correct.get(cell, 0)
        per_cell_acc[f"({cell[0]}, {cell[1]})"] = (corr / tot * 100.0) if tot > 0 else 0.0

    # Sorted cells
    sorted_cells = sorted(per_cell_total.keys(), key=lambda c: per_cell_acc[f"({c[0]}, {c[1]})"])
    worst_5 = [(f"({c[0]}, {c[1]})", per_cell_acc[f"({c[0]}, {c[1]})"]) for c in sorted_cells[:5]]
    best_5 = [(f"({c[0]}, {c[1]})", per_cell_acc[f"({c[0]}, {c[1]})"]) for c in sorted_cells[-5:][::-1]]

    # Center cell (5, 5)
    center_cell_acc = per_cell_acc.get("(5, 5)", None)

    # East (c >= 5) vs West (c < 5)
    east_accs = [per_cell_acc[f"({c[0]}, {c[1]})"] for c in per_cell_total.keys() if c[1] >= 5]
    west_accs = [per_cell_acc[f"({c[0]}, {c[1]})"] for c in per_cell_total.keys() if c[1] < 5]
    east_mean = float(np.mean(east_accs)) if east_accs else 0.0
    west_mean = float(np.mean(west_accs)) if west_accs else 0.0

    # Continuous Correlations with Latent Geometry Descriptors
    cell_acc_list = []
    desc_lists = {
        'disp_norm': [],
        'norm_cv': [],
        'centroid_dist': [],
        'centroid_cos': [],
        'min_neighbor_sep': [],
        'pairwise_cos': []
    }
    for cell in per_cell_total.keys():
        acc = per_cell_acc[f"({cell[0]}, {cell[1]})"]
        cell_acc_list.append(acc)
        d = latent_descriptors.get(cell, {})
        for k in desc_lists:
            desc_lists[k].append(d.get(k, 0.0))

    correlations = {}
    for k, v in desc_lists.items():
        if len(v) == 20 and np.std(v) > 1e-7 and np.std(cell_acc_list) > 1e-7:
            r = float(np.corrcoef(cell_acc_list, v)[0, 1])
        else:
            r = 0.0
        correlations[k] = r

    # Codebook metrics: empirical distinct vectors (L2 separation > 1e-3)
    with torch.no_grad():
        cb_weight = codebook.embedding.weight.detach().cpu()
        diffs = []
        distinct_reps = []
        for i in range(cb_weight.shape[0]):
            vec = cb_weight[i]
            if all(torch.norm(vec - rep).item() > 1e-3 for rep in distinct_reps):
                distinct_reps.append(vec)
            for j in range(i + 1, cb_weight.shape[0]):
                diffs.append(torch.norm(cb_weight[i] - cb_weight[j]).item())
        mean_token_dist = float(np.mean(diffs)) if diffs else 0.0
        active_tokens = len(distinct_reps)

    return {
        'acc_cardinal': acc_cardinal,
        'acc_null': acc_null,
        'benchmark_passed': acc_cardinal >= 98.0 and acc_null >= 98.0,
        'mean_latent_mse': mean_latent_mse,
        'mean_correct_mse': mean_correct_mse,
        'mean_incorrect_mse': mean_incorrect_mse,
        'delta_mse': delta_mse,
        'mean_margin': mean_margin,
        'dir_acc': dir_acc,
        'vertical_mean': vertical_mean,
        'horizontal_mean': horizontal_mean,
        'directional_gap': directional_gap,
        'worst_5_cells': worst_5,
        'best_5_cells': best_5,
        'center_cell_acc': center_cell_acc,
        'east_mean': east_mean,
        'west_mean': west_mean,
        'correlations': correlations,
        'mean_token_dist': mean_token_dist,
        'active_tokens': active_tokens,
        'per_cell_acc': per_cell_acc
    }

# -----------------------------------------------------------------------------
# 5. Pipeline Execution Orchestrator
# -----------------------------------------------------------------------------
def run_e4_pipeline(device: str = "cpu") -> Dict[str, Any]:
    start_time_iso = datetime.now(timezone.utc).isoformat()
    t_start = time.time()

    preflight_report = run_pre_flight_checks()
    train_cells, val_cells = get_spatial_partition()

    # Pre-generate datasets per seed to guarantee prefix preservation and inspect hashes
    seed_datasets = {}
    dataset_provenance = {}

    for seed in SEEDS:
        all_train_tuples, val_tuples = generate_seed_datasets(seed, train_cells, val_cells)
        # Verify prefix relationship
        d2500 = all_train_tuples[:2500]
        d10000 = all_train_tuples[:10000]
        assert d2500 == d10000[:2500], f"Prefix violation in seed {seed}!"

        seed_datasets[seed] = {
            'D2500': d2500,
            'D10000': d10000,
            'val': val_tuples
        }

        # Dataset hashes for provenance
        h2500 = hashlib.sha256(json.dumps(d2500, sort_keys=True).encode()).hexdigest()
        h10000 = hashlib.sha256(json.dumps(d10000, sort_keys=True).encode()).hexdigest()
        hval = hashlib.sha256(json.dumps(val_tuples, sort_keys=True).encode()).hexdigest()

        dataset_provenance[f"seed_{seed}"] = {
            'd2500_sha256': h2500,
            'd10000_sha256': h10000,
            'val_sha256': hval,
            'd2500_prefix_verified': True
        }
        print(f"[DATASET PROVENANCE] Seed {seed}: D2500 (SHA: {h2500[:16]}...), D10000 (SHA: {h10000[:16]}...) [PREFIX CONFIRMED]")

    with open(MANIFEST_DIR / "dataset_provenance.json", "w", encoding="utf-8") as f:
        json.dump(dataset_provenance, f, indent=2)

    # Pre-compute latent geometry descriptors for each seed's StateVAE
    latent_descriptors_by_seed = {}
    for seed in SEEDS:
        vae_path = REPO_ROOT / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
        vae = StateVAE(state_dim=32)
        vae.load_state_dict(torch.load(vae_path, map_location=device, weights_only=True))
        vae.to(device)
        latent_descriptors_by_seed[seed] = compute_latent_geometry_descriptors(vae, val_cells, device=device)

    # 12-run execution loop
    execution_results = {}
    run_logs = []
    total_runs = len(CONDITIONS) * len(SEEDS)
    completed_runs = 0

    print("\n=================================================================")
    print(f"LAUNCHING EXPERIMENT E4 MATRIX: {len(CONDITIONS)} CONDITIONS × {len(SEEDS)} SEEDS = {total_runs} RUNS")
    print("=================================================================\n")

    for cond_name, cond_cfg in CONDITIONS.items():
        N = cond_cfg['N']
        S_target = cond_cfg['S']
        expected_pres = cond_cfg['expected_pres']

        execution_results[cond_name] = {
            'config': cond_cfg,
            'runs': {}
        }

        for seed in SEEDS:
            completed_runs += 1
            run_id = f"E4_{cond_name}_seed{seed}"
            print(f">>> [{completed_runs}/{total_runs}] EXECUTING {run_id} (N={N}, Target S={S_target}) <<<")
            t_run_0 = time.time()

            # Select train tuples based on N
            train_tuples = seed_datasets[seed]['D2500'] if N == 2500 else seed_datasets[seed]['D10000']
            val_tuples = seed_datasets[seed]['val']

            train_ds = TransitionTupleDataset(train_tuples)
            val_ds = TransitionTupleDataset(val_tuples)

            gen = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=gen, drop_last=False)
            val_loader = DataLoader(val_ds, batch_size=100, shuffle=False)

            # Load frozen StateVAE
            vae_path = REPO_ROOT / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
            vae = StateVAE(state_dim=32)
            vae.load_state_dict(torch.load(vae_path, map_location=device, weights_only=True))
            vae.to(device)
            vae.eval()
            for p in vae.parameters():
                p.requires_grad = False

            # Model initialization
            torch.manual_seed(seed)
            codebook = VectorQuantizer(num_embeddings=6, embedding_dim=16, commitment_cost=0.25).to(device)
            executor = ProgramExecutor(state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128).to(device)

            init_cb_hash = hash_named_parameters(codebook)
            init_ex_hash = hash_named_parameters(executor)

            # Optimizer
            optimizer = torch.optim.AdamW(
                list(codebook.parameters()) + list(executor.parameters()),
                lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4
            )

            # Training loop governed strictly by global optimizer update counter
            step_count = 0
            epoch_count = 0
            actual_presentations = 0
            step_loss_log = []

            codebook.train()
            executor.train()

            while step_count < S_target:
                epoch_count += 1
                for batch in train_loader:
                    x_t = batch['x_t'].to(device)
                    x_tp1 = batch['x_tp1'].to(device)
                    token = batch['token'].to(device)
                    target_idx = batch['target_idx'].to(device)
                    B = x_t.size(0)

                    with torch.no_grad():
                        s_t = vae.encode(x_t, deterministic=True)
                        s_tp1_gt = vae.encode(x_tp1, deterministic=True)

                    optimizer.zero_grad()

                    # Cardinal loss
                    z_card = codebook.get_embedding(token)
                    s_pred = executor(s_t, z_card)
                    mse_loss = F.mse_loss(s_pred, s_tp1_gt)

                    # Decoded cross-entropy (lambda_ce = 0.5)
                    y_hat = vae.decode(s_pred).view(B, -1)
                    ce_loss = -torch.log(y_hat[torch.arange(B, device=device), target_idx] + 1e-7).mean()

                    # Synthetic null loss (lambda_null = 1.0)
                    null_tokens = torch.randint(4, 6, (B,), device=device)
                    z_null = codebook.get_embedding(null_tokens)
                    s_null_pred = executor(s_t, z_null)
                    null_loss = F.mse_loss(s_null_pred, s_t)

                    total_loss = mse_loss + 0.5 * ce_loss + 1.0 * null_loss
                    total_loss.backward()
                    optimizer.step()

                    step_count += 1
                    actual_presentations += B

                    if step_count % 200 == 0 or step_count == S_target:
                        step_loss_log.append({
                            'step': step_count,
                            'epoch_pass': epoch_count,
                            'loss': float(total_loss.item()),
                            'mse_loss': float(mse_loss.item()),
                            'ce_loss': float(ce_loss.item()),
                            'null_loss': float(null_loss.item())
                        })

                    if step_count >= S_target:
                        break

            run_train_time = time.time() - t_run_0

            # Strict presentation accounting assertions
            assert step_count == S_target, f"Step count mismatch! {step_count} != {S_target}"
            assert actual_presentations == expected_pres, (
                f"Sample presentation mismatch for {cond_name}! Actual: {actual_presentations}, Expected: {expected_pres}"
            )

            # Checkpoint final model hashes
            final_cb_hash = hash_named_parameters(codebook)
            final_ex_hash = hash_named_parameters(executor)

            # Evaluation
            eval_metrics = evaluate_condition_run(
                codebook, executor, vae, val_loader,
                latent_descriptors_by_seed[seed], device=device
            )

            # Save checkpoint
            ckpt_file = CKPT_DIR / f"{run_id}.pt"
            torch.save({
                'run_id': run_id,
                'condition': cond_name,
                'seed': seed,
                'N': N,
                'S': S_target,
                'presentations': actual_presentations,
                'passes': epoch_count,
                'init_codebook_hash': init_cb_hash,
                'init_executor_hash': init_ex_hash,
                'final_codebook_hash': final_cb_hash,
                'final_executor_hash': final_ex_hash,
                'codebook_state_dict': codebook.state_dict(),
                'executor_state_dict': executor.state_dict(),
                'eval_metrics': eval_metrics,
                'runtime_sec': run_train_time
            }, ckpt_file)

            ckpt_sha = sha256_file(ckpt_file)

            # Run record
            run_record = {
                'run_id': run_id,
                'condition': cond_name,
                'seed': seed,
                'N': N,
                'S_target': S_target,
                'actual_steps': step_count,
                'actual_presentations': actual_presentations,
                'passes': epoch_count,
                'runtime_sec': run_train_time,
                'ckpt_sha256': ckpt_sha,
                'acc_cardinal': eval_metrics['acc_cardinal'],
                'acc_null': eval_metrics['acc_null'],
                'benchmark_passed': eval_metrics['benchmark_passed'],
                'mean_latent_mse': eval_metrics['mean_latent_mse'],
                'delta_mse': eval_metrics['delta_mse'],
                'mean_margin': eval_metrics['mean_margin'],
                'vertical_mean': eval_metrics['vertical_mean'],
                'horizontal_mean': eval_metrics['horizontal_mean'],
                'directional_gap': eval_metrics['directional_gap'],
                'worst_5_cells': eval_metrics['worst_5_cells'],
                'best_5_cells': eval_metrics['best_5_cells'],
                'center_cell_acc': eval_metrics['center_cell_acc'],
                'east_mean': eval_metrics['east_mean'],
                'west_mean': eval_metrics['west_mean'],
                'correlations': eval_metrics['correlations']
            }

            execution_results[cond_name]['runs'][seed] = run_record
            run_logs.append(run_record)

            # Save individual run log
            with open(LOG_DIR / f"{run_id}_log.json", "w", encoding="utf-8") as f:
                json.dump({
                    'run_metadata': run_record,
                    'loss_log': step_loss_log,
                    'per_cell_acc': eval_metrics['per_cell_acc']
                }, f, indent=2)

            print(f"  [{run_id}] COMPLETED in {run_train_time:.2f}s | Pres: {actual_presentations} | Acc_cardinal: {eval_metrics['acc_cardinal']:.2f}% | Acc_null: {eval_metrics['acc_null']:.2f}% | Latent MSE: {eval_metrics['mean_latent_mse']:.4f}")

    total_experiment_duration = time.time() - t_start
    end_time_iso = datetime.now(timezone.utc).isoformat()

    # Aggregate condition results (Mean +- SD across N=3 seeds)
    condition_aggregates = {}
    for cond_name in CONDITIONS.keys():
        accs = [execution_results[cond_name]['runs'][s]['acc_cardinal'] for s in SEEDS]
        null_accs = [execution_results[cond_name]['runs'][s]['acc_null'] for s in SEEDS]
        mses = [execution_results[cond_name]['runs'][s]['mean_latent_mse'] for s in SEEDS]
        margins = [execution_results[cond_name]['runs'][s]['mean_margin'] for s in SEEDS]
        gaps = [execution_results[cond_name]['runs'][s]['directional_gap'] for s in SEEDS]

        condition_aggregates[cond_name] = {
            'acc_cardinal_mean': float(np.mean(accs)),
            'acc_cardinal_sd': float(np.std(accs, ddof=1)),
            'acc_cardinal_by_seed': {s: execution_results[cond_name]['runs'][s]['acc_cardinal'] for s in SEEDS},
            'acc_null_mean': float(np.mean(null_accs)),
            'acc_null_sd': float(np.std(null_accs, ddof=1)),
            'latent_mse_mean': float(np.mean(mses)),
            'latent_mse_sd': float(np.std(mses, ddof=1)),
            'margin_mean': float(np.mean(margins)),
            'margin_sd': float(np.std(margins, ddof=1)),
            'directional_gap_mean': float(np.mean(gaps)),
            'directional_gap_sd': float(np.std(gaps, ddof=1))
        }

    # Factorial contrasts (Descriptive Paired Contrasts)
    paired_contrasts = {}
    # Frozen E3 baseline cardinal accuracies: Seed 42: 85.30%, Seed 123: 70.30%, Seed 456: 69.50%
    E3_BASELINES = {42: 85.30, 123: 70.30, 456: 69.50}

    # Delta vs E3 Baseline
    delta_vs_e3 = {}
    for cond_name in CONDITIONS.keys():
        diffs = [execution_results[cond_name]['runs'][s]['acc_cardinal'] - E3_BASELINES[s] for s in SEEDS]
        delta_vs_e3[cond_name] = {
            'mean_diff': float(np.mean(diffs)),
            'sd_diff': float(np.std(diffs, ddof=1)),
            'by_seed': {s: diffs[i] for i, s in enumerate(SEEDS)}
        }

    # Factorial Contrasts:
    # C3 - C1 (Effect of Pool Expansion at Fixed Steps S=1000)
    c3_c1 = [execution_results['C3']['runs'][s]['acc_cardinal'] - execution_results['C1']['runs'][s]['acc_cardinal'] for s in SEEDS]
    # C2 - C1 (Effect of Extended Steps at Baseline Pool N=2500)
    c2_c1 = [execution_results['C2']['runs'][s]['acc_cardinal'] - execution_results['C1']['runs'][s]['acc_cardinal'] for s in SEEDS]
    # C4 - C2 (Effect of Pool Expansion at Extended Steps S=4000)
    c4_c2 = [execution_results['C4']['runs'][s]['acc_cardinal'] - execution_results['C2']['runs'][s]['acc_cardinal'] for s in SEEDS]
    # C4 - C3 (Effect of Extended Steps at Large Pool N=10000)
    c4_c3 = [execution_results['C4']['runs'][s]['acc_cardinal'] - execution_results['C3']['runs'][s]['acc_cardinal'] for s in SEEDS]
    # Interaction: (C4 - C2) - (C3 - C1)
    interaction = [c4_c2[i] - c3_c1[i] for i in range(len(SEEDS))]

    paired_contrasts['C3_minus_C1_pool_at_S1000'] = {'mean': float(np.mean(c3_c1)), 'sd': float(np.std(c3_c1, ddof=1)), 'by_seed': {s: c3_c1[i] for i, s in enumerate(SEEDS)}}
    paired_contrasts['C2_minus_C1_steps_at_N2500'] = {'mean': float(np.mean(c2_c1)), 'sd': float(np.std(c2_c1, ddof=1)), 'by_seed': {s: c2_c1[i] for i, s in enumerate(SEEDS)}}
    paired_contrasts['C4_minus_C2_pool_at_S4000'] = {'mean': float(np.mean(c4_c2)), 'sd': float(np.std(c4_c2, ddof=1)), 'by_seed': {s: c4_c2[i] for i, s in enumerate(SEEDS)}}
    paired_contrasts['C4_minus_C3_steps_at_N10000'] = {'mean': float(np.mean(c4_c3)), 'sd': float(np.std(c4_c3, ddof=1)), 'by_seed': {s: c4_c3[i] for i, s in enumerate(SEEDS)}}
    paired_contrasts['Factorial_Interaction'] = {'mean': float(np.mean(interaction)), 'sd': float(np.std(interaction, ddof=1)), 'by_seed': {s: interaction[i] for i, s in enumerate(SEEDS)}}

    # Save final results package
    final_results_payload = {
        'metadata': {
            'experiment': 'E4',
            'version': '1.2',
            'preregistration': 'INTERACT-E4-PREREGISTRATION-V1.2-FROZEN',
            'governance_status': 'E4 = EXECUTION COMPLETE',
            'start_time_iso': start_time_iso,
            'end_time_iso': end_time_iso,
            'total_runtime_seconds': total_experiment_duration,
            'total_runs_attempted': total_runs,
            'total_runs_completed': completed_runs
        },
        'preflight_verification': preflight_report,
        'dataset_provenance': dataset_provenance,
        'condition_aggregates': condition_aggregates,
        'delta_vs_e3_baseline': delta_vs_e3,
        'paired_contrasts': paired_contrasts,
        'execution_results': execution_results
    }

    results_file = RESULTS_DIR / "E4_FINAL_RESULTS.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(final_results_payload, f, indent=2)

    # Compute SHA-256 manifest of all generated files in E4_results
    artifact_hashes = {}
    for root, _, files in os.walk(E4_RESULTS_DIR):
        for fname in sorted(files):
            fp = Path(root) / fname
            if fp == MANIFEST_DIR / "artifact_manifest.json":
                continue
            rel_path = fp.relative_to(E4_RESULTS_DIR).as_posix()
            artifact_hashes[rel_path] = sha256_file(fp)

    with open(MANIFEST_DIR / "artifact_manifest.json", "w", encoding="utf-8") as f:
        json.dump(artifact_hashes, f, indent=2)

    print("\n=================================================================")
    print("EXPERIMENT E4 EXECUTION COMPLETE: 12/12 RUNS CERTIFIED")
    print(f"Total Duration: {total_experiment_duration:.2f} seconds")
    print(f"Artifacts preserved in: {E4_RESULTS_DIR}")
    print("=================================================================\n")

    return final_results_payload

if __name__ == "__main__":
    run_e4_pipeline()
