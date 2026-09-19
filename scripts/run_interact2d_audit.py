"""
INTERACT-2D: Hostile Statistical Audit of NEO Residuals and Intervention Detectability
Zero code modifications to NEO, detectors, or checkpoints.
AUDIT ONLY.
"""

import os
import sys
import json
import math
import hashlib
from typing import Dict, List, Any, Tuple
import numpy as np
import scipy.stats as stats
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact2.theory import Theory
from src.interact2.detection import (
    AnomalyDetector,
    calibrate_detection_threshold,
    compute_step_residual
)
from src.interact2.dataset import (
    PartitionedGridWorldDataset,
    execute_ground_truth,
    DELTAS,
    GRID_SIZE
)
from src.data.gridworld import PRIMITIVES, PRIMITIVE_TO_IDX

EXPECTED_HASHES = {
    "neo_alpha033_seed42.pt": "57c07dd72c9e54916d27d3df2458d5fcd9cd8ca7372918d92274308c7870849b",
    "neo_alpha033_seed123.pt": "262e49372473160ee800f1727146edb8ed5506166ef39d841d4ad89f4125f024",
    "neo_alpha033_seed456.pt": "9deb1a3035a378dfbb2b73bc093c8b4fac57a020c8d979ffdd4fcbc18191a187",
    "state_vae_alpha033_seed42.pt": "66cc8bc25e5caaeb791edef86254cc6e1ad7967bb6ced1910636a4926384aa14",
    "state_vae_alpha033_seed123.pt": "10fc9d708a9d3bc29de70c3ec72eed52223e7528c545083cbfc42d9394ee86cf",
    "state_vae_alpha033_seed456.pt": "dca1f1643ca53a55165932d09469fc05d9c76fdc69f96eede8f91566537d40b4",
    "checkpoints_manifest.json": "2cab56499237135dca80c3f242a29db32adf832ac02ab4ca455ddd116361f6b7",
    "neo.py": "9ab1a89f0435bd52f58740c77f37e3bca624025facb074795d3be5dd0c4c2e37"
}

def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def classify_spatial(r: int, c: int) -> str:
    is_corner = (r in (0, 9)) and (c in (0, 9))
    if is_corner:
        return 'corner'
    is_boundary = (r in (0, 9)) or (c in (0, 9))
    if is_boundary:
        return 'boundary'
    return 'interior'

def cliffs_delta(lst1: np.ndarray, lst2: np.ndarray) -> float:
    # Non-parametric effect size
    # Using scipy mstats or rank-based computation
    n1 = len(lst1)
    n2 = len(lst2)
    if n1 == 0 or n2 == 0:
        return 0.0
    # Use Mann-Whitney U to calculate Cliff's delta: delta = 2*U / (n1*n2) - 1
    u_stat, _ = stats.mannwhitneyu(lst1, lst2, alternative='two-sided')
    return float(2.0 * u_stat / (n1 * n2) - 1.0)

def distribution_overlap(x: np.ndarray, y: np.ndarray, bins: int = 50, range_tuple: Tuple[float, float] = (0.0, 3.7)) -> float:
    # Compute histogram intersection / empirical overlap coefficient
    hist_x, _ = np.histogram(x, bins=bins, range=range_tuple, density=True)
    hist_y, _ = np.histogram(y, bins=bins, range=range_tuple, density=True)
    bin_width = (range_tuple[1] - range_tuple[0]) / bins
    overlap = np.sum(np.minimum(hist_x, hist_y)) * bin_width
    return float(min(1.0, max(0.0, overlap)))

def bootstrap_diff(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, rng_seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(rng_seed)
    mean_diffs = []
    med_diffs = []
    nx, ny = len(x), len(y)
    for _ in range(n_boot):
        bx = rng.choice(x, size=nx, replace=True)
        by = rng.choice(y, size=ny, replace=True)
        mean_diffs.append(float(np.mean(by) - np.mean(bx)))
        med_diffs.append(float(np.median(by) - np.median(bx)))
    return {
        'mean_diff_obs': float(np.mean(y) - np.mean(x)),
        'mean_diff_ci95': [float(np.percentile(mean_diffs, 2.5)), float(np.percentile(mean_diffs, 97.5))],
        'med_diff_obs': float(np.median(y) - np.median(x)),
        'med_diff_ci95': [float(np.percentile(med_diffs, 2.5)), float(np.percentile(med_diffs, 97.5))]
    }

def run_audit():
    checkpoint_dir = os.path.join(repo_root, "checkpoints")
    results_dir = os.path.join(repo_root, "results")
    out_dir = os.path.join(results_dir, "interact2d")
    figs_dir = os.path.join(out_dir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    print("=" * 80)
    print("INTERACT-2D: HOSTILE STATISTICAL AUDIT OF NEO RESIDUALS & DETECTABILITY")
    print("=" * 80)

    # 1. Verify Checkpoint Hashes
    print("\n[SECTION 1] Audit of Frozen Artifacts & Provenance...")
    hash_audit = {}
    for filename, expected_hash in EXPECTED_HASHES.items():
        if filename == "neo.py":
            filepath = os.path.join(repo_root, "src", "models", "neo.py")
        else:
            filepath = os.path.join(checkpoint_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing required artifact: {filepath}")
        actual_hash = compute_sha256(filepath)
        matches = (actual_hash == expected_hash)
        hash_audit[filename] = {
            'path': filepath,
            'expected_sha256': expected_hash,
            'actual_sha256': actual_hash,
            'matches': matches
        }
        if not matches:
            raise ValueError(f"CRITICAL HASH MISMATCH on {filename}!")
        print(f"  [OK] {filename} verified bit-for-bit identical.")

    # Confirm previous results directories remain intact
    for res_name in ["interact1a", "interact2", "interact2r"]:
        res_path = os.path.join(results_dir, res_name)
        assert os.path.exists(res_path), f"CRITICAL: {res_path} is missing!"
        n_files = len(os.listdir(res_path))
        print(f"  [OK] Frozen results directory {res_name} intact ({n_files} files).")

    seeds = [42, 123, 456]
    audit_results = {
        'provenance': hash_audit,
        'seeds': {},
        'overall_summary': {}
    }

    # Load frozen calibration thresholds from INTERACT-2R summary
    with open(os.path.join(results_dir, "interact2r", "interact2r_summary.json"), "r") as f:
        interact2r_summary = json.load(f)

    for seed in seeds:
        print(f"\n================================================================================")
        print(f">>> AUDITING SEED {seed} <<<")
        print(f"================================================================================")
        theory = Theory.load(seed, checkpoint_dir)
        dataset = PartitionedGridWorldDataset(seed=seed)
        calib_frozen = interact2r_summary[f"seed_{seed}"]["calibration"]
        k_ref = calib_frozen['k_ref']
        tau_detect = calib_frozen['tau_detect']
        delta_max = 3.7000
        max_possible_increment = max(0.0, delta_max - k_ref)

        print(f"  Theory Mapping M(a): {theory.mapping}")
        print(f"  Frozen k_ref: {k_ref:.5f}")
        print(f"  Frozen tau_detect: {tau_detect:.5f}")
        print(f"  Max Possible 1-Step Increment: {max_possible_increment:.5f}")
        if max_possible_increment == 0.0:
            print("  [CRITICAL] k_ref >= delta_max -> DETECTOR MATHEMATICALLY PARALYZED!")

        seed_data = {
            'seed': seed,
            'mapping': theory.mapping,
            'frozen_calibration': calib_frozen,
            'delta_max': delta_max,
            'max_possible_increment': max_possible_increment,
        }

        # ----------------------------------------------------------------------
        # A. Exhaustive 400 Grid Transitions (Ground Truth & Exact Accuracy)
        # ----------------------------------------------------------------------
        print("\n  [A] Exhaustive 400-Transition Grid Evaluation...")
        grid_eval = []
        for r in range(10):
            for c in range(10):
                for act in PRIMITIVES:
                    nr, nc = execute_ground_truth(r, c, act, scenario='baseline_stationary')
                    d, dc, dnll = compute_step_residual(theory, (r, c), act, (nr, nc), alpha_disc=0.70)
                    pred_rc = theory.predict_next_pos((r, c), act)
                    grid_eval.append({
                        'r': r, 'c': c, 'action': act,
                        'true_next': [nr, nc],
                        'pred_next': [pred_rc[0], pred_rc[1]],
                        'delta': d, 'delta_coord': dc, 'delta_nll': dnll,
                        'spatial_cat': classify_spatial(r, c),
                        'is_clamped': (r == nr and c == nc),
                        'codebook_token': theory.mapping[act]
                    })

        coord_errors = sum(1 for g in grid_eval if g['delta_coord'] == 1.0)
        coord_error_rate = coord_errors / len(grid_eval)
        print(f"    Total Grid Transitions: {len(grid_eval)}")
        print(f"    Coordinate Mismatches: {coord_errors} / {len(grid_eval)} ({coord_error_rate*100:.2f}%)")
        print(f"    Spatial Accuracy: {(1.0 - coord_error_rate)*100:.2f}%")

        seed_data['grid_exhaustive'] = {
            'total_transitions': len(grid_eval),
            'coordinate_mismatches': coord_errors,
            'coordinate_error_rate': coord_error_rate,
            'spatial_accuracy': 1.0 - coord_error_rate,
            'mean_delta': float(np.mean([g['delta'] for g in grid_eval])),
            'median_delta': float(np.median([g['delta'] for g in grid_eval])),
            'std_delta': float(np.std([g['delta'] for g in grid_eval]))
        }

        # ----------------------------------------------------------------------
        # B. Large Stationary Sequential Evaluation Set (N=2,000 Trajectories)
        # ----------------------------------------------------------------------
        print("\n  [B] Collecting Large Stationary Trajectory Set (N=2,000 trajectories)...")
        rng_stat = np.random.default_rng(seed + 10001)
        stat_trajectories = []
        stat_step_deltas = []
        stat_step_coord = []
        stat_step_nll = []
        stat_by_primitive = {'U': [], 'R': [], 'D': [], 'L': []}
        stat_by_spatial = {'interior': [], 'boundary': [], 'corner': []}
        stat_by_token = {token: [] for token in range(6)}
        stat_by_length = {2: [], 3: [], 4: [], 5: []}
        stat_by_transition_type = {'movement': [], 'boundary_clamp': []}
        spatial_grid_deltas = [[[] for _ in range(10)] for _ in range(10)]

        for traj_i in range(2000):
            L = int(rng_stat.integers(2, 6)) # 2, 3, 4, 5
            prog = "".join(rng_stat.choice(PRIMITIVES, size=L))
            r = int(rng_stat.integers(0, 10))
            c = int(rng_stat.integers(0, 10))
            states = [[r, c]]
            curr_r, curr_c = r, c
            traj_deltas = []

            for act in prog:
                nr, nc = execute_ground_truth(curr_r, curr_c, act, scenario='baseline_stationary')
                d, dc, dnll = compute_step_residual(theory, (curr_r, curr_c), act, (nr, nc), alpha_disc=0.70)
                traj_deltas.append(d)
                stat_step_deltas.append(d)
                stat_step_coord.append(dc)
                stat_step_nll.append(dnll)
                stat_by_primitive[act].append(d)
                sp_cat = classify_spatial(curr_r, curr_c)
                stat_by_spatial[sp_cat].append(d)
                token = theory.mapping[act]
                stat_by_token[token].append(d)
                stat_by_length[L].append(d)
                if curr_r == nr and curr_c == nc:
                    stat_by_transition_type['boundary_clamp'].append(d)
                else:
                    stat_by_transition_type['movement'].append(d)
                spatial_grid_deltas[curr_r][curr_c].append(d)

                curr_r, curr_c = nr, nc
                states.append([curr_r, curr_c])

            stat_trajectories.append({
                'program': prog,
                'states': states,
                'deltas': traj_deltas,
                'length': L
            })

        stat_deltas_arr = np.array(stat_step_deltas)
        stat_coord_arr = np.array(stat_step_coord)
        stat_nll_arr = np.array(stat_step_nll)

        # Compute exact quantiles for stationary distribution
        quantiles_targets = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
        q_dict = {f"q_{q}": float(np.quantile(stat_deltas_arr, q)) for q in quantiles_targets}

        seed_data['stationary_distribution'] = {
            'num_trajectories': len(stat_trajectories),
            'num_steps': len(stat_deltas_arr),
            'mean_delta': float(np.mean(stat_deltas_arr)),
            'median_delta': float(np.median(stat_deltas_arr)),
            'std_delta': float(np.std(stat_deltas_arr)),
            'var_delta': float(np.var(stat_deltas_arr)),
            'min_delta': float(np.min(stat_deltas_arr)),
            'max_delta': float(np.max(stat_deltas_arr)),
            'quantiles': q_dict,
            'coordinate_error_mean': float(np.mean(stat_coord_arr)),
            'coordinate_contrib_mean': float(np.mean(0.70 * stat_coord_arr)),
            'nll_mean': float(np.mean(stat_nll_arr)),
            'clipped_nll_mean': float(np.mean(np.minimum(stat_nll_arr, 10.0))),
            'nll_contrib_mean': float(np.mean(0.30 * np.minimum(stat_nll_arr, 10.0))),
            'coord_pct_of_delta': float(np.mean(0.70 * stat_coord_arr) / np.mean(stat_deltas_arr) * 100.0),
            'nll_pct_of_delta': float(np.mean(0.30 * np.minimum(stat_nll_arr, 10.0)) / np.mean(stat_deltas_arr) * 100.0)
        }

        # ----------------------------------------------------------------------
        # C. Conditional Residual Heterogeneity Analysis
        # ----------------------------------------------------------------------
        print("  [C] Calculating Conditional Stratifications...")
        # Primitive stratification
        prim_stats = {}
        for p in PRIMITIVES:
            arr = np.array(stat_by_primitive[p])
            prim_stats[p] = {
                'count': len(arr),
                'mean': float(np.mean(arr)),
                'median': float(np.median(arr)),
                'std': float(np.std(arr)),
                'q25': float(np.percentile(arr, 25)),
                'q75': float(np.percentile(arr, 75))
            }

        # Spatial position stratification
        spatial_stats = {}
        for sp in ['interior', 'boundary', 'corner']:
            arr = np.array(stat_by_spatial[sp])
            spatial_stats[sp] = {
                'count': len(arr),
                'mean': float(np.mean(arr)),
                'median': float(np.median(arr)),
                'std': float(np.std(arr)),
                'q25': float(np.percentile(arr, 25)),
                'q75': float(np.percentile(arr, 75))
            }

        # Codebook token stratification
        token_stats = {}
        for tok in range(6):
            arr = np.array(stat_by_token[tok])
            if len(arr) > 0:
                token_stats[f"token_{tok}"] = {
                    'count': len(arr),
                    'mean': float(np.mean(arr)),
                    'median': float(np.median(arr)),
                    'std': float(np.std(arr))
                }

        # Program length stratification
        length_stats = {}
        for L in [2, 3, 4, 5]:
            arr = np.array(stat_by_length[L])
            length_stats[f"L_{L}"] = {
                'count': len(arr),
                'mean': float(np.mean(arr)),
                'median': float(np.median(arr)),
                'std': float(np.std(arr))
            }

        # Transition type stratification
        trans_stats = {}
        for tt in ['movement', 'boundary_clamp']:
            arr = np.array(stat_by_transition_type[tt])
            trans_stats[tt] = {
                'count': len(arr),
                'mean': float(np.mean(arr)),
                'median': float(np.median(arr)),
                'std': float(np.std(arr))
            }

        # 10x10 spatial grid heatmap
        grid_heatmap = np.zeros((10, 10))
        for r in range(10):
            for c in range(10):
                if spatial_grid_deltas[r][c]:
                    grid_heatmap[r, c] = float(np.mean(spatial_grid_deltas[r][c]))

        seed_data['conditional_heterogeneity'] = {
            'by_primitive': prim_stats,
            'by_spatial_category': spatial_stats,
            'by_codebook_token': token_stats,
            'by_program_length': length_stats,
            'by_transition_type': trans_stats,
            'grid_heatmap': grid_heatmap.tolist()
        }

        # ----------------------------------------------------------------------
        # D. Temporal Dependence Analysis
        # ----------------------------------------------------------------------
        print("  [D] Calculating Temporal Autocorrelation & Run-Lengths...")
        # Autocorrelation lag-1 to lag-4
        lags = [1, 2, 3, 4]
        autocorr = {}
        for lag in lags:
            x_pairs = []
            y_pairs = []
            for traj in stat_trajectories:
                d_list = traj['deltas']
                if len(d_list) > lag:
                    for t in range(len(d_list) - lag):
                        x_pairs.append(d_list[t])
                        y_pairs.append(d_list[t + lag])
            if len(x_pairs) > 10:
                corr, pval = stats.pearsonr(x_pairs, y_pairs)
                autocorr[f"lag_{lag}"] = {'correlation': float(corr), 'p_value': float(pval), 'pairs': len(x_pairs)}
            else:
                autocorr[f"lag_{lag}"] = {'correlation': 0.0, 'p_value': 1.0, 'pairs': len(x_pairs)}

        # Consecutive high-residual events
        # Threshold 1: k_ref
        high_kref_events = []
        for traj in stat_trajectories:
            curr_run = 0
            for d in traj['deltas']:
                if d > k_ref:
                    curr_run += 1
                else:
                    if curr_run > 0:
                        high_kref_events.append(curr_run)
                    curr_run = 0
            if curr_run > 0:
                high_kref_events.append(curr_run)

        # Empirical probabilities of consecutive steps > k_ref
        total_transitions = len(stat_deltas_arr)
        p_1 = float(np.mean(stat_deltas_arr > k_ref))
        # 2, 3, 4 consecutive in actual trajectories
        c2, c3, c4 = 0, 0, 0
        tot_sub2, tot_sub3, tot_sub4 = 0, 0, 0
        for traj in stat_trajectories:
            deltas = traj['deltas']
            for t in range(len(deltas) - 1):
                tot_sub2 += 1
                if deltas[t] > k_ref and deltas[t+1] > k_ref:
                    c2 += 1
            for t in range(len(deltas) - 2):
                tot_sub3 += 1
                if deltas[t] > k_ref and deltas[t+1] > k_ref and deltas[t+2] > k_ref:
                    c3 += 1
            for t in range(len(deltas) - 3):
                tot_sub4 += 1
                if deltas[t] > k_ref and deltas[t+1] > k_ref and deltas[t+2] > k_ref and deltas[t+3] > k_ref:
                    c4 += 1

        seed_data['temporal_dependence'] = {
            'autocorrelation': autocorr,
            'p_high_kref_1': p_1,
            'p_high_kref_2': float(c2 / tot_sub2) if tot_sub2 > 0 else 0.0,
            'p_high_kref_3': float(c3 / tot_sub3) if tot_sub3 > 0 else 0.0,
            'p_high_kref_4': float(c4 / tot_sub4) if tot_sub4 > 0 else 0.0,
            'run_length_max': int(max(high_kref_events)) if high_kref_events else 0,
            'run_length_mean': float(np.mean(high_kref_events)) if high_kref_events else 0.0
        }

        # ----------------------------------------------------------------------
        # E. Intervention Effect Sizes (Condition T vs Scenario 1 vs Scenario 2)
        # ----------------------------------------------------------------------
        print("  [E] Evaluating Intervention Scenarios...")
        # Protocols:
        # We generate paired evaluation sets of N=2,000 trajectories for:
        # 1. Natural Exploration Stream (random walk over {U, R, D, L})
        # 2. Targeted Stream (repeated action R)
        rng_eval = np.random.default_rng(seed + 20002)

        # Pre-generate 2,000 exploration programs & starts
        exp_specs = []
        for _ in range(2000):
            L = int(rng_eval.integers(2, 6))
            prog = "".join(rng_eval.choice(PRIMITIVES, size=L))
            r = int(rng_eval.integers(0, 10))
            c = int(rng_eval.integers(0, 10))
            exp_specs.append((prog, r, c))

        # Pre-generate 2,000 targeted programs & starts
        tgt_specs = []
        for _ in range(2000):
            L = int(rng_eval.integers(2, 6))
            prog = "R" * L
            r = int(rng_eval.integers(0, 10))
            c = int(rng_eval.integers(0, 10))
            tgt_specs.append((prog, r, c))

        def evaluate_stream(specs: List[Tuple[str, int, int]], scenario: str) -> Dict[str, Any]:
            all_deltas = []
            traj_smax = []
            by_prim = {'U': [], 'R': [], 'D': [], 'L': []}
            by_spatial = {'interior': [], 'boundary': [], 'corner': []}

            for prog, r, c in specs:
                curr_r, curr_c = r, c
                s_cusum = 0.0
                s_max = 0.0
                for act in prog:
                    nr, nc = execute_ground_truth(curr_r, curr_c, act, scenario=scenario)
                    # Hostile compliance: Residual is computed blindly on (curr_pos, act, next_pos)
                    d, _, _ = compute_step_residual(theory, (curr_r, curr_c), act, (nr, nc), alpha_disc=0.70)
                    all_deltas.append(d)
                    by_prim[act].append(d)
                    sp_cat = classify_spatial(curr_r, curr_c)
                    by_spatial[sp_cat].append(d)

                    s_cusum = max(0.0, s_cusum + d - k_ref)
                    if s_cusum > s_max:
                        s_max = s_cusum
                    curr_r, curr_c = nr, nc
                traj_smax.append(s_max)

            return {
                'deltas': np.array(all_deltas),
                's_max': np.array(traj_smax),
                'by_primitive': by_prim,
                'by_spatial': by_spatial
            }

        # Collect data for Stationary T, Scenario 1 (R->L), Scenario 2 (R->Diag)
        exp_T = evaluate_stream(exp_specs, 'baseline_stationary')
        exp_S1 = evaluate_stream(exp_specs, 'scenario1_aliased')
        exp_S2 = evaluate_stream(exp_specs, 'scenario2_diagonal')

        tgt_T = evaluate_stream(tgt_specs, 'baseline_stationary')
        tgt_S1 = evaluate_stream(tgt_specs, 'scenario1_aliased')
        tgt_S2 = evaluate_stream(tgt_specs, 'scenario2_diagonal')

        def compute_comparison(d_base: np.ndarray, d_interv: np.ndarray) -> Dict[str, Any]:
            mu_base = float(np.mean(d_base))
            mu_interv = float(np.mean(d_interv))
            med_base = float(np.median(d_base))
            med_interv = float(np.median(d_interv))
            std_base = float(np.std(d_base))
            std_interv = float(np.std(d_interv))
            pooled_std = float(np.sqrt(0.5 * (std_base**2 + std_interv**2)))

            cohen_d = float((mu_interv - mu_base) / (pooled_std + 1e-9))
            cliff_d = cliffs_delta(d_base, d_interv)
            overlap = distribution_overlap(d_base, d_interv)

            u_stat, u_pval = stats.mannwhitneyu(d_base, d_interv, alternative='two-sided')
            ks_stat, ks_pval = stats.ks_2samp(d_base, d_interv)

            snr_classic = float(abs(mu_interv - mu_base) / (std_base + 1e-9))
            mad_base = float(np.median(np.abs(d_base - med_base)))
            snr_robust = float(abs(med_interv - med_base) / (mad_base + 1e-9))

            boot = bootstrap_diff(d_base, d_interv, n_boot=1000, rng_seed=seed)

            return {
                'mean_stationary': mu_base,
                'mean_intervened': mu_interv,
                'median_stationary': med_base,
                'median_intervened': med_interv,
                'std_stationary': std_base,
                'std_intervened': std_interv,
                'abs_mean_effect': float(mu_interv - mu_base),
                'abs_med_effect': float(med_interv - med_base),
                'rel_effect_mean': float((mu_interv - mu_base) / (std_base + 1e-9)),
                'cohens_d': cohen_d,
                'cliffs_delta': cliff_d,
                'distribution_overlap': overlap,
                'snr_classical': snr_classic,
                'snr_robust': snr_robust,
                'mann_whitney_u': float(u_stat),
                'mann_whitney_p': float(u_pval),
                'ks_statistic': float(ks_stat),
                'ks_p': float(ks_pval),
                'bootstrap': boot
            }

        seed_data['interventions'] = {
            'exploration_stream': {
                'scenario1_vs_T': compute_comparison(exp_T['deltas'], exp_S1['deltas']),
                'scenario2_vs_T': compute_comparison(exp_T['deltas'], exp_S2['deltas'])
            },
            'targeted_stream': {
                'scenario1_vs_T': compute_comparison(tgt_T['deltas'], tgt_S1['deltas']),
                'scenario2_vs_T': compute_comparison(tgt_T['deltas'], tgt_S2['deltas'])
            }
        }

        # ----------------------------------------------------------------------
        # F. Primitive-Specific Intervention Signal Audit
        # ----------------------------------------------------------------------
        print("  [F] Primitive-Specific Signal Isolation...")
        prim_signal = {}
        for sc_name, sc_data in [('scenario1_aliased', exp_S1), ('scenario2_diagonal', exp_S2)]:
            prim_signal[sc_name] = {}
            for p in PRIMITIVES:
                base_p = np.array(exp_T['by_primitive'][p])
                interv_p = np.array(sc_data['by_primitive'][p])
                comp = compute_comparison(base_p, interv_p)
                prim_signal[sc_name][p] = {
                    'mean_T': comp['mean_stationary'],
                    'mean_Tprime': comp['mean_intervened'],
                    'abs_effect': comp['abs_mean_effect'],
                    'cohens_d': comp['cohens_d'],
                    'cliffs_delta': comp['cliffs_delta'],
                    'snr': comp['snr_classical'],
                    'p_val': comp['mann_whitney_p']
                }

        seed_data['primitive_specific_signal'] = prim_signal

        # ----------------------------------------------------------------------
        # G. Spatial Interaction Analysis
        # ----------------------------------------------------------------------
        print("  [G] Spatial Category Interaction Audit...")
        sp_signal = {}
        for sc_name, sc_data in [('scenario1_aliased', exp_S1), ('scenario2_diagonal', exp_S2)]:
            sp_signal[sc_name] = {}
            for sp in ['interior', 'boundary', 'corner']:
                base_sp = np.array(exp_T['by_spatial'][sp])
                interv_sp = np.array(sc_data['by_spatial'][sp])
                comp = compute_comparison(base_sp, interv_sp)
                sp_signal[sc_name][sp] = {
                    'mean_T': comp['mean_stationary'],
                    'mean_Tprime': comp['mean_intervened'],
                    'abs_effect': comp['abs_mean_effect'],
                    'cohens_d': comp['cohens_d'],
                    'cliffs_delta': comp['cliffs_delta'],
                    'snr': comp['snr_classical'],
                    'p_val': comp['mann_whitney_p']
                }

        seed_data['spatial_interaction'] = sp_signal

        # ----------------------------------------------------------------------
        # H. Detectability Under Frozen CUSUM across Horizons
        # ----------------------------------------------------------------------
        print("  [H] Frozen CUSUM Detectability Evaluation across Horizons...")
        horizons = [1, 2, 3, 4, 5, 10, 25]
        cusum_eval = {}

        for L in horizons:
            # Generate 1,000 trajectories of exact length L for each condition
            rng_L = np.random.default_rng(seed + 30000 + L)
            specs_L = []
            specs_tgt_L = []
            for _ in range(1000):
                prog_exp = "".join(rng_L.choice(PRIMITIVES, size=L))
                prog_tgt = "R" * L
                r = int(rng_L.integers(0, 10))
                c = int(rng_L.integers(0, 10))
                specs_L.append((prog_exp, r, c))
                specs_tgt_L.append((prog_tgt, r, c))

            def get_cusum_stats(specs, scenario):
                smax_list = []
                flagged_count = 0
                for prog, r, c in specs:
                    curr_r, curr_c = r, c
                    s_m = 0.0
                    s_max = 0.0
                    is_flagged = False
                    for act in prog:
                        nr, nc = execute_ground_truth(curr_r, curr_c, act, scenario=scenario)
                        d, _, _ = compute_step_residual(theory, (curr_r, curr_c), act, (nr, nc), alpha_disc=0.70)
                        s_m = max(0.0, s_m + d - k_ref)
                        if s_m > s_max:
                            s_max = s_m
                        if s_m >= tau_detect and not is_flagged:
                            is_flagged = True
                        curr_r, curr_c = nr, nc
                    smax_list.append(s_max)
                    if is_flagged:
                        flagged_count += 1
                return np.array(smax_list), flagged_count / len(specs)

            smax_stat, fpr = get_cusum_stats(specs_L, 'baseline_stationary')
            smax_exp_s1, tpr_exp_s1 = get_cusum_stats(specs_L, 'scenario1_aliased')
            smax_exp_s2, tpr_exp_s2 = get_cusum_stats(specs_L, 'scenario2_diagonal')
            smax_tgt_s1, tpr_tgt_s1 = get_cusum_stats(specs_tgt_L, 'scenario1_aliased')
            smax_tgt_s2, tpr_tgt_s2 = get_cusum_stats(specs_tgt_L, 'scenario2_diagonal')

            # Separation measure (Kolmogorov-Smirnov distance between S_max distributions)
            sep_exp_s1 = float(stats.ks_2samp(smax_stat, smax_exp_s1).statistic)
            sep_exp_s2 = float(stats.ks_2samp(smax_stat, smax_exp_s2).statistic)
            sep_tgt_s1 = float(stats.ks_2samp(smax_stat, smax_tgt_s1).statistic)
            sep_tgt_s2 = float(stats.ks_2samp(smax_stat, smax_tgt_s2).statistic)

            cusum_eval[f"L_{L}"] = {
                'horizon': L,
                'stationary_fpr': float(fpr),
                'mean_smax_stationary': float(np.mean(smax_stat)),
                'max_smax_stationary': float(np.max(smax_stat)),
                'exploration': {
                    'scenario1': {'tpr': float(tpr_exp_s1), 'mean_smax': float(np.mean(smax_exp_s1)), 'ks_sep': sep_exp_s1},
                    'scenario2': {'tpr': float(tpr_exp_s2), 'mean_smax': float(np.mean(smax_exp_s2)), 'ks_sep': sep_exp_s2},
                },
                'targeted': {
                    'scenario1': {'tpr': float(tpr_tgt_s1), 'mean_smax': float(np.mean(smax_tgt_s1)), 'ks_sep': sep_tgt_s1},
                    'scenario2': {'tpr': float(tpr_tgt_s2), 'mean_smax': float(np.mean(smax_tgt_s2)), 'ks_sep': sep_tgt_s2},
                }
            }

        seed_data['cusum_detectability_by_horizon'] = cusum_eval
        audit_results['seeds'][f"seed_{seed}"] = seed_data

    # ----------------------------------------------------------------------
    # Multiplicity Correction (Benjamini-Hochberg FDR)
    # ----------------------------------------------------------------------
    print("\n[SECTION 11] Performing Multiplicity Adjustment (Benjamini-Hochberg)...")
    all_p_values = []
    p_meta = []
    for s_key, s_dict in audit_results['seeds'].items():
        for st_key, st_dict in s_dict['interventions'].items():
            for sc_key, comp in st_dict.items():
                p_val = comp['mann_whitney_p']
                all_p_values.append(p_val)
                p_meta.append((s_key, st_key, sc_key, 'overall'))
        for sc_key, p_dict in s_dict['primitive_specific_signal'].items():
            for p, p_res in p_dict.items():
                p_val = p_res['p_val']
                all_p_values.append(p_val)
                p_meta.append((s_key, 'primitive_specific', sc_key, p))

    # BH FDR procedure
    m = len(all_p_values)
    sorted_indices = np.argsort(all_p_values)
    sorted_p = np.array(all_p_values)[sorted_indices]
    q_values = np.zeros(m)
    min_q = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        q = (sorted_p[i] * m) / rank
        min_q = min(min_q, q)
        q_values[i] = min(1.0, min_q)

    # Put q-values back
    bh_results = {}
    for idx, orig_idx in enumerate(sorted_indices):
        key = "_".join(p_meta[orig_idx])
        bh_results[key] = {
            'raw_p': float(sorted_p[idx]),
            'bh_q': float(q_values[idx]),
            'significant_005': bool(q_values[idx] < 0.05)
        }

    audit_results['multiplicity_audit'] = {
        'total_hypotheses': m,
        'tests': bh_results
    }

    # ----------------------------------------------------------------------
    # PLOTTING DIAGNOSTIC FIGURES (Section 15)
    # ----------------------------------------------------------------------
    print("\n[SECTION 15] Generating 7 Diagnostic Figures...")

    # Figure 1: Stationary Delta Distribution per Seed
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, seed in enumerate(seeds):
        s_data = audit_results['seeds'][f"seed_{seed}"]
        stat_dist = s_data['stationary_distribution']
        k_ref = s_data['frozen_calibration']['k_ref']
        tau = s_data['frozen_calibration']['tau_detect']
        ax = axes[idx]
        # Re-generate or pull sample
        d_mean = stat_dist['mean_delta']
        d_med = stat_dist['median_delta']
        d_std = stat_dist['std_delta']

        # Plot representation
        coord_contrib = stat_dist['coordinate_contrib_mean']
        nll_contrib = stat_dist['nll_contrib_mean']

        ax.bar(['0.70 * Coord Error', '0.30 * NLL (Clipped)', 'Total Delta'],
               [coord_contrib, nll_contrib, d_mean],
               color=['#d95f02', '#7570b3', '#1b9e77'], alpha=0.85, edgecolor='black')
        ax.axhline(k_ref, color='crimson', linestyle='--', linewidth=2, label=f'k_ref = {k_ref:.3f}')
        ax.axhline(3.70, color='black', linestyle=':', linewidth=1.5, label='delta_max = 3.70')
        ax.set_title(f"Seed {seed}: Baseline Residual Breakdown\nMean={d_mean:.3f}, Median={d_med:.3f}, Std={d_std:.3f}", fontsize=11)
        ax.set_ylabel("Discrepancy (delta)")
        ax.set_ylim(0, 4.0)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig1_path = os.path.join(figs_dir, "fig1_stationary_delta_distribution.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"  [FIG 1] Saved: {fig1_path}")

    # Figure 2: Stationary vs Intervention Delta Distributions
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, seed in enumerate(seeds):
        s_data = audit_results['seeds'][f"seed_{seed}"]
        ax = axes[idx]
        # Pull means & quantiles
        comp_s1 = s_data['interventions']['exploration_stream']['scenario1_vs_T']
        comp_s2 = s_data['interventions']['exploration_stream']['scenario2_vs_T']

        labels = ['Stationary (T)', 'Scen 1 (R->L)', 'Scen 2 (R->Diag)']
        means = [comp_s1['mean_stationary'], comp_s1['mean_intervened'], comp_s2['mean_intervened']]
        stds = [comp_s1['std_stationary'], comp_s1['std_intervened'], comp_s2['std_intervened']]
        k_ref = s_data['frozen_calibration']['k_ref']

        bars = ax.bar(labels, means, yerr=stds, capsize=5, color=['#2b83ba', '#d7191c', '#fdae61'], edgecolor='black', alpha=0.85)
        ax.axhline(k_ref, color='darkred', linestyle='--', linewidth=2, label=f'k_ref = {k_ref:.3f}')
        ax.axhline(3.70, color='gray', linestyle=':', linewidth=1.5, label='delta_max = 3.70')
        ax.set_title(f"Seed {seed}: Natural Exploration Stream\nDelta T={means[0]:.3f} vs S1={means[1]:.3f} vs S2={means[2]:.3f}", fontsize=11)
        ax.set_ylabel("Step Residual (delta)")
        ax.set_ylim(0, 4.5)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig2_path = os.path.join(figs_dir, "fig2_stationary_vs_intervention_delta.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"  [FIG 2] Saved: {fig2_path}")

    # Figure 3: Residual Distribution by Primitive
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, seed in enumerate(seeds):
        s_data = audit_results['seeds'][f"seed_{seed}"]
        ax = axes[idx]
        prims = PRIMITIVES
        t_means = [s_data['conditional_heterogeneity']['by_primitive'][p]['mean'] for p in prims]
        s1_means = [s_data['primitive_specific_signal']['scenario1_aliased'][p]['mean_Tprime'] for p in prims]
        s2_means = [s_data['primitive_specific_signal']['scenario2_diagonal'][p]['mean_Tprime'] for p in prims]

        x = np.arange(len(prims))
        width = 0.25
        ax.bar(x - width, t_means, width, label='Stationary (T)', color='#4575b4', edgecolor='black')
        ax.bar(x, s1_means, width, label='Scen 1 (R->L)', color='#d73027', edgecolor='black')
        ax.bar(x + width, s2_means, width, label='Scen 2 (R->Diag)', color='#fee090', edgecolor='black')

        ax.set_xticks(x)
        ax.set_xticklabels(prims, fontsize=11)
        ax.set_ylabel("Mean Residual (delta)")
        ax.set_title(f"Seed {seed}: Residuals Conditioned on Primitive\nActive Mappings: {s_data['mapping']}", fontsize=10)
        ax.set_ylim(0, 4.0)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig3_path = os.path.join(figs_dir, "fig3_residual_by_primitive.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"  [FIG 3] Saved: {fig3_path}")

    # Figure 4: Residual Distribution by Spatial Category
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, seed in enumerate(seeds):
        s_data = audit_results['seeds'][f"seed_{seed}"]
        ax = axes[idx]
        cats = ['interior', 'boundary', 'corner']
        t_means = [s_data['conditional_heterogeneity']['by_spatial_category'][c]['mean'] for c in cats]
        s1_means = [s_data['spatial_interaction']['scenario1_aliased'][c]['mean_Tprime'] for c in cats]
        s2_means = [s_data['spatial_interaction']['scenario2_diagonal'][c]['mean_Tprime'] for c in cats]

        x = np.arange(len(cats))
        width = 0.25
        ax.bar(x - width, t_means, width, label='Stationary (T)', color='#313695', edgecolor='black')
        ax.bar(x, s1_means, width, label='Scen 1 (R->L)', color='#a50026', edgecolor='black')
        ax.bar(x + width, s2_means, width, label='Scen 2 (R->Diag)', color='#fdae61', edgecolor='black')

        ax.set_xticks(x)
        ax.set_xticklabels(['Interior\n(64 cells)', 'Boundary\n(32 cells)', 'Corner\n(4 cells)'], fontsize=10)
        ax.set_ylabel("Mean Residual (delta)")
        ax.set_title(f"Seed {seed}: Spatial Category Stratification", fontsize=11)
        ax.set_ylim(0, 4.0)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    fig4_path = os.path.join(figs_dir, "fig4_residual_by_spatial_category.png")
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    print(f"  [FIG 4] Saved: {fig4_path}")

    # Figure 5: CUSUM S_max Distributions / Detectability across Horizons
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    horiz_list = [1, 2, 3, 4, 5, 10, 25]
    for idx, seed in enumerate(seeds):
        s_data = audit_results['seeds'][f"seed_{seed}"]
        ax = axes[idx]
        cusum_h = s_data['cusum_detectability_by_horizon']

        stat_fpr = [cusum_h[f"L_{L}"]['stationary_fpr'] * 100 for L in horiz_list]
        exp_s1_tpr = [cusum_h[f"L_{L}"]['exploration']['scenario1']['tpr'] * 100 for L in horiz_list]
        exp_s2_tpr = [cusum_h[f"L_{L}"]['exploration']['scenario2']['tpr'] * 100 for L in horiz_list]
        tgt_s1_tpr = [cusum_h[f"L_{L}"]['targeted']['scenario1']['tpr'] * 100 for L in horiz_list]
        tgt_s2_tpr = [cusum_h[f"L_{L}"]['targeted']['scenario2']['tpr'] * 100 for L in horiz_list]

        ax.plot(horiz_list, stat_fpr, 'k-o', linewidth=2.5, label='Stationary FPR')
        ax.plot(horiz_list, exp_s1_tpr, 'r--s', label='Exp Scen 1 TPR')
        ax.plot(horiz_list, exp_s2_tpr, 'm--^', label='Exp Scen 2 TPR')
        ax.plot(horiz_list, tgt_s1_tpr, 'r-D', linewidth=2, label='Targeted Scen 1 TPR')
        ax.plot(horiz_list, tgt_s2_tpr, 'm-v', linewidth=2, label='Targeted Scen 2 TPR')

        ax.set_title(f"Seed {seed}: Detection Rate (%) vs Horizon L\n(k_ref={s_data['frozen_calibration']['k_ref']:.2f}, tau={s_data['frozen_calibration']['tau_detect']:.2f})", fontsize=10)
        ax.set_xlabel("Trajectory Horizon L")
        ax.set_ylabel("Detection Rate (%)")
        ax.set_ylim(-5, 105)
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig5_path = os.path.join(figs_dir, "fig5_cusum_smax_distributions.png")
    plt.savefig(fig5_path, dpi=300)
    plt.close()
    print(f"  [FIG 5] Saved: {fig5_path}")

    # Figure 6: Effect Sizes across Seeds
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Panel 1: Cohen's d
    ax1 = axes[0]
    seed_labels = [f"Seed {s}" for s in seeds]
    x = np.arange(len(seeds))
    w = 0.20
    d_exp_s1 = [audit_results['seeds'][f"seed_{s}"]['interventions']['exploration_stream']['scenario1_vs_T']['cohens_d'] for s in seeds]
    d_exp_s2 = [audit_results['seeds'][f"seed_{s}"]['interventions']['exploration_stream']['scenario2_vs_T']['cohens_d'] for s in seeds]
    d_tgt_s1 = [audit_results['seeds'][f"seed_{s}"]['interventions']['targeted_stream']['scenario1_vs_T']['cohens_d'] for s in seeds]
    d_tgt_s2 = [audit_results['seeds'][f"seed_{s}"]['interventions']['targeted_stream']['scenario2_vs_T']['cohens_d'] for s in seeds]

    ax1.bar(x - 1.5*w, d_exp_s1, w, label='Exp Scen 1', color='#74add1', edgecolor='black')
    ax1.bar(x - 0.5*w, d_exp_s2, w, label='Exp Scen 2', color='#fdae61', edgecolor='black')
    ax1.bar(x + 0.5*w, d_tgt_s1, w, label='Targeted Scen 1', color='#313695', edgecolor='black')
    ax1.bar(x + 1.5*w, d_tgt_s2, w, label='Targeted Scen 2', color='#a50026', edgecolor='black')
    ax1.set_xticks(x)
    ax1.set_xticklabels(seed_labels, fontsize=11)
    ax1.set_ylabel("Cohen's d (Effect Size)")
    ax1.set_title("Standardized Effect Size (Cohen's d) Across Seeds", fontsize=11)
    ax1.axhline(0.2, color='gray', linestyle=':', alpha=0.7, label='Small (0.2)')
    ax1.axhline(0.8, color='black', linestyle='--', alpha=0.7, label='Large (0.8)')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3, axis='y')

    # Panel 2: Classical SNR
    ax2 = axes[1]
    snr_exp_s1 = [audit_results['seeds'][f"seed_{s}"]['interventions']['exploration_stream']['scenario1_vs_T']['snr_classical'] for s in seeds]
    snr_exp_s2 = [audit_results['seeds'][f"seed_{s}"]['interventions']['exploration_stream']['scenario2_vs_T']['snr_classical'] for s in seeds]
    snr_tgt_s1 = [audit_results['seeds'][f"seed_{s}"]['interventions']['targeted_stream']['scenario1_vs_T']['snr_classical'] for s in seeds]
    snr_tgt_s2 = [audit_results['seeds'][f"seed_{s}"]['interventions']['targeted_stream']['scenario2_vs_T']['snr_classical'] for s in seeds]

    ax2.bar(x - 1.5*w, snr_exp_s1, w, label='Exp Scen 1', color='#74add1', edgecolor='black')
    ax2.bar(x - 0.5*w, snr_exp_s2, w, label='Exp Scen 2', color='#fdae61', edgecolor='black')
    ax2.bar(x + 0.5*w, snr_tgt_s1, w, label='Targeted Scen 1', color='#313695', edgecolor='black')
    ax2.bar(x + 1.5*w, snr_tgt_s2, w, label='Targeted Scen 2', color='#a50026', edgecolor='black')
    ax2.set_xticks(x)
    ax2.set_xticklabels(seed_labels, fontsize=11)
    ax2.set_ylabel("Signal-to-Noise Ratio (SNR)")
    ax2.set_title("Signal-to-Noise Ratio (SNR = |delta_mu| / sigma_T)", fontsize=11)
    ax2.axhline(0.5, color='orange', linestyle='--', alpha=0.8, label='Detectable floor (0.5)')
    ax2.axhline(2.0, color='green', linestyle='--', alpha=0.8, label='Robust signal (2.0)')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig6_path = os.path.join(figs_dir, "fig6_effect_sizes_across_seeds.png")
    plt.savefig(fig6_path, dpi=300)
    plt.close()
    print(f"  [FIG 6] Saved: {fig6_path}")

    # Figure 7: Sample CUSUM Trajectories
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for idx, seed in enumerate(seeds):
        s_data = audit_results['seeds'][f"seed_{seed}"]
        ax = axes[idx]
        theory = Theory.load(seed, checkpoint_dir)
        k_ref = s_data['frozen_calibration']['k_ref']
        tau = s_data['frozen_calibration']['tau_detect']

        # Trace 10 steps of R under T, Scenario 1, Scenario 2 starting from (4, 4)
        prog_sample = "RRRRRRRRRR"
        def trace_sample(scen):
            curr_r, curr_c = 4, 4
            s_hist = [0.0]
            s_val = 0.0
            for act in prog_sample:
                nr, nc = execute_ground_truth(curr_r, curr_c, act, scenario=scen)
                d, _, _ = compute_step_residual(theory, (curr_r, curr_c), act, (nr, nc), alpha_disc=0.70)
                s_val = max(0.0, s_val + d - k_ref)
                s_hist.append(s_val)
                curr_r, curr_c = nr, nc
            return s_hist

        h_T = trace_sample('baseline_stationary')
        h_s1 = trace_sample('scenario1_aliased')
        h_s2 = trace_sample('scenario2_diagonal')

        steps = list(range(len(h_T)))
        ax.plot(steps, h_T, 'k-o', linewidth=2, label='Stationary (T)')
        ax.plot(steps, h_s1, 'r-s', linewidth=2, label='Scen 1 (R->L)')
        ax.plot(steps, h_s2, 'm-^', linewidth=2, label='Scen 2 (R->Diag)')
        ax.axhline(tau, color='crimson', linestyle='--', linewidth=2, label=f'tau_detect = {tau:.2f}')

        ax.set_title(f"Seed {seed}: Representative CUSUM Path (10x R)\n(k_ref={k_ref:.3f}, tau={tau:.3f})", fontsize=10)
        ax.set_xlabel("Sequential Timestep t")
        ax.set_ylabel("CUSUM Accumulator S_t")
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig7_path = os.path.join(figs_dir, "fig7_cusum_trajectories_sample.png")
    plt.savefig(fig7_path, dpi=300)
    plt.close()
    print(f"  [FIG 7] Saved: {fig7_path}")

    # ----------------------------------------------------------------------
    # Save Manifest
    # ----------------------------------------------------------------------
    manifest_path = os.path.join(out_dir, "interact2d_statistical_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\n[COMPLETE] Statistical Manifest written to: {manifest_path}")

if __name__ == "__main__":
    run_audit()
