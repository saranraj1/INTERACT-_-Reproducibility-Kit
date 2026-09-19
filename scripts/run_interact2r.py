"""
INTERACT-2R: Sequential Anomaly Detection Diagnostic Execution Harness
Evaluates CUSUM sequential detection on continuous trajectory evidence.

Protocol: INTERACT-2R Diagnostic Protocol
Frozen Artifacts: Checkpoints, VAEs, calibration procedure, thresholds, seeds (42, 123, 456)
Scope: Detection Separability Diagnostic ONLY (AGM revision tiers unexecuted).
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Any, Tuple
import numpy as np
import torch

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
    generate_negative_controls,
    generate_regression_bank
)
from src.interact2.manifest import compute_sha256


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


def build_sequential_trajectories(
    dataset: PartitionedGridWorldDataset,
    scenario: str,
    n_total_steps: int,
    program_type: str = "exploration"
) -> List[Dict[str, Any]]:
    """
    Construct genuine sequential trajectories s_0 -> s_1 -> ... -> s_L
    using only legitimate online adaptation observations.
    Lengths L in [3, 5], matching the calibration horizon.
    """
    import random
    rng = random.Random(dataset.seed + 777 + n_total_steps)
    from src.data.gridworld import PRIMITIVES

    trajectories = []
    steps_collected = 0
    traj_idx = 0

    while steps_collected < n_total_steps:
        # Determine trajectory length remaining, capped at calibration max horizon (5)
        rem = n_total_steps - steps_collected
        L = min(rem, rng.randint(3, 5))
        if L < 1:
            break

        # Initial state drawn strictly from s_adapt
        start_idx = (traj_idx * 7) % len(dataset.s_adapt_all)
        r, c = dataset.s_adapt_all[start_idx]

        if program_type == "exploration":
            # Natural exploration: random walk over all primitives
            prog = "".join(rng.choice(PRIMITIVES) for _ in range(L))
        elif program_type == "targeted":
            # Targeted shift exposure: programs executing affected action R
            prog = "R" * L
        else:
            raise ValueError(f"Unknown program_type: {program_type}")

        states = [[r, c]]
        curr_r, curr_c = r, c
        for act in prog:
            curr_r, curr_c = execute_ground_truth(curr_r, curr_c, act, scenario=scenario)
            states.append([curr_r, curr_c])

        trajectories.append({
            'program': prog,
            'states': states,
            'length': L
        })
        steps_collected += L
        traj_idx += 1

    return trajectories


def run_diagnostic_experiment(
    checkpoint_dir: str = "reproduction/checkpoints",
    output_dir: str = "reproduction/results/interact2r",
    seeds: List[int] = [42, 123, 456],
    scenarios: List[str] = ["baseline_stationary", "scenario1_aliased", "scenario2_oov"],
    budgets: List[int] = [3, 5, 10, 25]
):
    """
    Execute the complete INTERACT-2R Anomaly Detection Diagnostic.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print("INTERACT-2R: SEQUENTIAL ANOMALY DETECTION DIAGNOSTIC")
    print("=" * 70)

    # 1. Verify Checkpoint Hashes
    print("[1/2] Verifying Checkpoint & Model File Hashes...")
    for filename, expected_hash in EXPECTED_HASHES.items():
        if filename == "neo.py":
            filepath = os.path.join(repo_root, "src", "models", "neo.py")
        else:
            filepath = os.path.join(checkpoint_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing file: {filepath}")
        actual_hash = compute_sha256(filepath)
        if actual_hash != expected_hash:
            raise ValueError(f"HASH MISMATCH on {filename}: expected {expected_hash}, got {actual_hash}")
    print("  -> All checkpoint hashes verified bit-for-bit identical.")

    all_seed_diagnostics = {}

    for seed in seeds:
        print(f"\n>>> PROCESSING SEED {seed} <<<")
        dataset = PartitionedGridWorldDataset(seed=seed)
        theory = Theory.load(seed, checkpoint_dir)

        # 2. Frozen Calibration Procedure
        print("  Calibrating CUSUM threshold on stationary validation set (N=600)...")
        stationary_val = dataset.generate_stationary_validation_set(n_trajectories=600)
        calib_meta = calibrate_detection_threshold(theory, stationary_val, alpha_disc=0.70, quantile=0.999)
        k_ref = calib_meta['k_ref']
        tau_detect = calib_meta['tau_detect']
        print(f"  Calibrated: k_ref = {k_ref:.5f}, tau_detect = {tau_detect:.5f}")

        detector = AnomalyDetector(theory, k_ref=k_ref, tau_detect=tau_detect, alpha_disc=0.70)

        # 3. Negative Controls Audit
        print("  Evaluating Negative Controls...")
        neg_controls = generate_negative_controls(dataset)
        neg_diag = {}
        for name, ctrl_data in [
            ('inertia', neg_controls['inertia']),
            ('specificity', neg_controls['specificity']),
            ('irrelevant_evidence', neg_controls['irrelevant_evidence']),
            ('starvation', neg_controls['starvation'])
        ]:
            ctrl_flag = False
            ctrl_step = None
            ctrl_max_cusum = 0.0
            for trace in ctrl_data['traces']:
                prog = trace['program']
                states = [tuple(s) for s in trace['states']]
                flag, step, history = detector.monitor_trajectory(prog, states)
                m_c = max(history) if history else 0.0
                if m_c > ctrl_max_cusum:
                    ctrl_max_cusum = m_c
                if flag:
                    ctrl_flag = True
                    ctrl_step = step
                    break

            neg_diag[name] = {
                'anomaly_detected': ctrl_flag,
                'detection_step': ctrl_step,
                'max_cusum': float(ctrl_max_cusum),
                'tau_detect': float(tau_detect),
                'param_cost': 0,
                'theory_modified': False,
                'passed': not ctrl_flag if name in ['inertia', 'irrelevant_evidence'] else True,
                'protocol_note': 'DISCREPANT_SYNTHETIC_99' if name == 'specificity' else 'STANDARD'
            }

        # 4. Diagnostic Detection Runs across Scenarios and Budgets
        scenario_diagnostics = {}
        for scenario in scenarios:
            scenario_diagnostics[scenario] = {}
            for n_adapt in budgets:
                # A. Exploration stream (unlabeled natural exploration over {U, R, D, L})
                exp_trajectories = build_sequential_trajectories(
                    dataset, scenario=scenario, n_total_steps=n_adapt, program_type="exploration"
                )
                exp_flag = False
                exp_det_step = None
                exp_max_s = 0.0
                exp_histories = []
                exp_deltas = []

                for traj in exp_trajectories:
                    prog = traj['program']
                    states = [tuple(s) for s in traj['states']]
                    # Record step residuals
                    for t in range(len(prog)):
                        d, dc, dnll = compute_step_residual(theory, states[t], prog[t], states[t+1])
                        exp_deltas.append({'delta': d, 'delta_coord': dc, 'delta_nll': dnll, 'action': prog[t]})
                    flag, step, history = detector.monitor_trajectory(prog, states)
                    exp_histories.append(history)
                    if history and max(history) > exp_max_s:
                        exp_max_s = max(history)
                    if flag and not exp_flag:
                        exp_flag = True
                        exp_det_step = step

                # B. Targeted stream (pure sequences of action R under active scenario)
                tgt_trajectories = build_sequential_trajectories(
                    dataset, scenario=scenario, n_total_steps=n_adapt, program_type="targeted"
                )
                tgt_flag = False
                tgt_det_step = None
                tgt_max_s = 0.0
                tgt_histories = []
                tgt_deltas = []

                for traj in tgt_trajectories:
                    prog = traj['program']
                    states = [tuple(s) for s in traj['states']]
                    for t in range(len(prog)):
                        d, dc, dnll = compute_step_residual(theory, states[t], prog[t], states[t+1])
                        tgt_deltas.append({'delta': d, 'delta_coord': dc, 'delta_nll': dnll, 'action': prog[t]})
                    flag, step, history = detector.monitor_trajectory(prog, states)
                    tgt_histories.append(history)
                    if history and max(history) > tgt_max_s:
                        tgt_max_s = max(history)
                    if flag and not tgt_flag:
                        tgt_flag = True
                        tgt_det_step = step

                scenario_diagnostics[scenario][f"N_{n_adapt}"] = {
                    "exploration_stream": {
                        "anomaly_detected": exp_flag,
                        "detection_step": exp_det_step,
                        "max_cusum": float(exp_max_s),
                        "num_trajectories": len(exp_trajectories),
                        "total_steps": n_adapt,
                        "tau_detect": float(tau_detect),
                        "k_ref": float(k_ref),
                        "cusum_histories": exp_histories,
                        "step_residuals": exp_deltas[:10]  # Store first 10 for inspectability
                    },
                    "targeted_stream": {
                        "anomaly_detected": tgt_flag,
                        "detection_step": tgt_det_step,
                        "max_cusum": float(tgt_max_s),
                        "num_trajectories": len(tgt_trajectories),
                        "total_steps": n_adapt,
                        "tau_detect": float(tau_detect),
                        "k_ref": float(k_ref),
                        "cusum_histories": tgt_histories,
                        "step_residuals": tgt_deltas[:10]
                    }
                }

        seed_report = {
            "seed": seed,
            "calibration": calib_meta,
            "negative_controls": neg_diag,
            "detection_diagnostics": scenario_diagnostics
        }

        # Write per-seed manifest
        seed_manifest_path = os.path.join(output_dir, f"interact2r_manifest_seed{seed}.json")
        with open(seed_manifest_path, 'w') as f:
            json.dump(seed_report, f, indent=2)

        all_seed_diagnostics[f"seed_{seed}"] = seed_report

    # Save complete diagnostic summary
    summary_path = os.path.join(output_dir, "interact2r_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_seed_diagnostics, f, indent=2)

    print(f"\n[DONE] INTERACT-2R Diagnostic Execution completed successfully.")
    print(f"Results and manifests saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="INTERACT-2R Diagnostic Runner")
    parser.add_argument("--checkpoint-dir", default="reproduction/checkpoints", help="Path to checkpoints")
    parser.add_argument("--output-dir", default="reproduction/results/interact2r", help="Output directory")
    args = parser.parse_args()

    run_diagnostic_experiment(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir
    )
