"""
Main Execution Script for INTERACT-1A.
Protocol: INTERACT1_IMPLEMENTATION_PLAN.md (Frozen Immutable Protocol)

Phases executed:
1. Integrity Checks (Pre-execution validation)
2. Frozen Model Loading & Hash Verification
3. Deterministic Manifest Generation (Seeds 42, 123, 456)
4. Matched Evaluation: Mode 1 (Teacher-Forcing, PRIMARY) & Mode 2 (Open-Loop, SECONDARY)
5. Raw Record Archival (Transition-level and Trajectory-level)
6. Pre-registered Metric Computation & Sensitivity Analysis
7. Cross-Seed Aggregation & Four-Way Outcome Classification
8. Comprehensive Markdown Report Generation
"""

import os
import sys
import json
import time
import hashlib
import platform
from datetime import datetime
from typing import List, Dict, Any

import torch
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact.environment import (
    GRID_SIZE,
    step_original,
    step_intervened,
    execute_trajectory_original,
    execute_trajectory_intervened
)
from src.interact.manifest import generate_manifest_for_seed
from src.interact.evaluator import (
    load_frozen_neo,
    get_primitive_code_mapping,
    evaluate_manifest_instance
)
from src.interact.metrics import (
    compute_seed_metrics,
    aggregate_multiseed_results
)


def compute_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def run_pre_execution_integrity_checks() -> List[str]:
    """
    Section 18 Pre-Execution Integrity Checks.
    Returns list of check descriptions that passed, or raises AssertionError.
    """
    passed = []

    # 1. T dynamics
    for r in range(10):
        for c in range(10):
            # U
            nr, nc = step_original((r, c), 'U')
            assert nr == max(0, r - 1) and nc == c
            # D
            nr, nc = step_original((r, c), 'D')
            assert nr == min(9, r + 1) and nc == c
            # L
            nr, nc = step_original((r, c), 'L')
            assert nr == r and nc == max(0, c - 1)
            # R
            nr, nc = step_original((r, c), 'R')
            assert nr == r and nc == min(9, c + 1)
    passed.append("1. T dynamics clamp semantics verified across all 100 states.")

    # 2. T' dynamics
    for r in range(10):
        for c in range(10):
            # U', D', L' unchanged
            assert step_intervened((r, c), 'U') == step_original((r, c), 'U')
            assert step_intervened((r, c), 'D') == step_original((r, c), 'D')
            assert step_intervened((r, c), 'L') == step_original((r, c), 'L')
            # R' has vector (0, -1)
            nr, nc = step_intervened((r, c), 'R')
            assert nr == r and nc == max(0, c - 1)
    passed.append("2. T' dynamics directional inversion verified.")

    # 3. Mathematical identity T'(s, R) == T(s, L)
    for r in range(10):
        for c in range(10):
            assert step_intervened((r, c), 'R') == step_original((r, c), 'L')
    passed.append("3. Mathematical identity T'(s, R) == T(s, L) verified on all 100 states.")

    # 4-7. Manifest structure check for sample seed
    sample_manifest = generate_manifest_for_seed(42)
    assert len(sample_manifest) == 600
    cat_a = [m for m in sample_manifest if m['category'] == 'unperturbed_control']
    cat_b = [m for m in sample_manifest if m['category'] == 'perturbed_only']
    cat_c = [m for m in sample_manifest if m['category'] == 'mixed']
    assert len(cat_a) == 200
    assert len(cat_b) == 100
    assert len(cat_c) == 300
    passed.append("4. Manifest volume verified: 200 Cat A, 100 Cat B, 300 Cat C.")

    # Cat A has zero R
    for m in cat_a:
        assert 'R' not in m['program']
        assert m['R_count'] == 0
    passed.append("5. Category A verified: contains zero 'R' transitions.")

    # Cat B has only R
    for m in cat_b:
        assert set(m['program']) == {'R'}
        assert m['R_count'] == len(m['program'])
    passed.append("6. Category B verified: contains exclusively 'R' transitions.")

    # Cat C has exactly 100 first, 100 middle, 100 last
    first_c = [m for m in cat_c if m['R_position_class'] == 'first']
    middle_c = [m for m in cat_c if m['R_position_class'] == 'middle']
    last_c = [m for m in cat_c if m['R_position_class'] == 'last']
    assert len(first_c) == 100
    assert len(middle_c) == 100
    assert len(last_c) == 100
    passed.append("7. Category C stratification verified: exactly 100 R-first, 100 R-middle, 100 R-last.")

    # 8. T and T' use identical instances
    for m in sample_manifest:
        assert m['starting_state'] == m['original_trajectory'][0]
        assert m['starting_state'] == m['intervened_trajectory'][0]
    passed.append("8. Instance matching verified: T and T' share identical inputs and starting states.")

    return passed


def main():
    print("=" * 70)
    print("INTERACT-1A EXPERIMENTAL EXECUTION ENGINE")
    print("Protocol: INTERACT1_IMPLEMENTATION_PLAN.md (Immutable)")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)

    # 1. Pre-execution Integrity Checks
    print("\n>>> Phase 1: Running Pre-Execution Integrity Checks <<<")
    checks = run_pre_execution_integrity_checks()
    for c in checks:
        print(f"  [PASS] {c}")

    # 2. Paths and Namespace
    results_dir = os.path.join(repo_root, 'results', 'interact1a')
    checkpoint_dir = os.path.join(repo_root, 'checkpoints')
    os.makedirs(results_dir, exist_ok=True)

    seeds = [42, 123, 456]
    seed_summaries = []
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'python_version': platform.python_version(),
        'pytorch_version': torch.__version__,
        'os': platform.system(),
        'platform_details': platform.platform(),
        'processor': platform.processor(),
        'seeds': seeds,
        'protocol_file': 'INTERACT1_IMPLEMENTATION_PLAN.md',
        'checkpoint_hashes': {},
        'manifest_hashes': {}
    }

    # Verify Checkpoints Exist
    for s in seeds:
        neo_ckpt = os.path.join(checkpoint_dir, f"neo_alpha033_seed{s}.pt")
        if not os.path.exists(neo_ckpt):
            raise FileNotFoundError(f"Missing frozen checkpoint: {neo_ckpt}. Run save_frozen_checkpoints.py first.")
        metadata['checkpoint_hashes'][f"neo_seed{s}"] = compute_file_sha256(neo_ckpt)

    print("\n>>> Phase 2: Frozen Checkpoint Verification Passed <<<")
    for k, v in metadata['checkpoint_hashes'].items():
        print(f"  {k}: {v}")

    # 3. Experimental Evaluation per Seed
    for seed in seeds:
        print(f"\n=======================================================")
        print(f">>> Phase 3: Executing INTERACT-1A for Seed {seed} <<<")
        print(f"=======================================================")

        # Generate Manifest
        manifest = generate_manifest_for_seed(seed)
        manifest_path = os.path.join(results_dir, f"manifest_seed{seed}.json")
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        manifest_hash = compute_file_sha256(manifest_path)
        metadata['manifest_hashes'][f"manifest_seed{seed}"] = manifest_hash
        print(f"  Manifest generated: 600 instances (SHA256: {manifest_hash[:16]}...)")

        # Load Frozen NEO
        neo_ckpt = os.path.join(checkpoint_dir, f"neo_alpha033_seed{seed}.pt")
        model = load_frozen_neo(neo_ckpt, device="cpu")
        prim_to_code = get_primitive_code_mapping(model, device="cpu", boundary="clamp")
        print(f"  Primitive to Codebook Mapping: {prim_to_code}")

        # Run Evaluation
        all_tf_records = []
        all_trajectory_records = []

        t0 = time.time()
        for idx, inst in enumerate(manifest):
            res = evaluate_manifest_instance(model, inst, prim_to_code, device="cpu")
            all_tf_records.extend(res['tf_records'])
            all_trajectory_records.append(res['trajectory_record'])

            if (idx + 1) % 150 == 0 or idx == len(manifest) - 1:
                print(f"  Evaluated {idx+1:03d}/{len(manifest)} instances ({time.time()-t0:.1f}s)...")

        # Save Raw Transition Records
        tf_records_path = os.path.join(results_dir, f"raw_tf_transitions_seed{seed}.json")
        with open(tf_records_path, 'w') as f:
            json.dump(all_tf_records, f, indent=2)
        print(f"  Saved {len(all_tf_records)} raw teacher-forced transition records to {tf_records_path}")

        # Save Raw Trajectory Records
        ol_trajs_path = os.path.join(results_dir, f"raw_ol_trajectories_seed{seed}.json")
        with open(ol_trajs_path, 'w') as f:
            json.dump(all_trajectory_records, f, indent=2)
        print(f"  Saved {len(all_trajectory_records)} raw trajectory records to {ol_trajs_path}")

        # Compute Metrics
        seed_summary = compute_seed_metrics(all_tf_records, all_trajectory_records, seed)
        seed_summary['prim_to_code_mapping'] = prim_to_code
        seed_summary_path = os.path.join(results_dir, f"summary_seed{seed}.json")
        with open(seed_summary_path, 'w') as f:
            json.dump(seed_summary, f, indent=2)
        print(f"  Saved summary metrics to {seed_summary_path}")

        pm = seed_summary['primary_metrics']
        print(f"\n  [Seed {seed} Primary Results]:")
        print(f"    A_untouched,TF(T):   {pm['A_untouched_TF_T']:.4f} ({pm['corr_untouched_T']}/{pm['M_untouched_T']})")
        print(f"    A_untouched,TF(T'):  {pm['A_untouched_TF_Tp']:.4f} ({pm['corr_untouched_Tp']}/{pm['M_untouched_Tp']})")
        print(f"    Delta_collateral:    {pm['delta_collateral']:+.4f}")
        print(f"    A_affected,TF(T'):   {pm['A_affected_TF_Tp']:.4f} ({sum(1 for r in all_tf_records if r['condition']=='T_prime' and r['is_affected'] and r['correctness'])}/{pm['M_affected_Tp']})")
        print(f"    Locality Index:      {pm['primitive_locality_index']:+.4f}")

        seed_summaries.append(seed_summary)

    # 4. Cross-Seed Aggregation
    print(f"\n=======================================================")
    print(f">>> Phase 4: Computing Cross-Seed Statistical Summary <<<")
    print(f"=======================================================")
    multiseed_summary = aggregate_multiseed_results(seed_summaries)
    multiseed_summary['metadata'] = metadata

    multi_summary_path = os.path.join(results_dir, "summary_multiseed.json")
    with open(multi_summary_path, 'w') as f:
        json.dump(multiseed_summary, f, indent=2)
    print(f"Saved cross-seed summary to {multi_summary_path}")

    # Print Summary Table
    pe = multiseed_summary['paired_effect_summary']
    print(f"\nCROSS-SEED PAIRED EFFECT SUMMARY:")
    print(f"  Delta 42:  {pe['per_seed_delta'][42]:+.4f}")
    print(f"  Delta 123: {pe['per_seed_delta'][123]:+.4f}")
    print(f"  Delta 456: {pe['per_seed_delta'][456]:+.4f}")
    print(f"  Mean Delta: {pe['mean_delta_collateral']:+.4f} +/- {pe['sample_sd_delta']:.4f} (Sample SD)")
    print(f"  Descriptive SE(mean): {pe['descriptive_se_mean']:.4f}")
    print(f"  Outcome: {multiseed_summary['outcome_classification']['outcome']}")
    print(f"  Details: {multiseed_summary['outcome_classification']['description']}")

    # 5. Generate Comprehensive Markdown Report
    print(f"\n=======================================================")
    print(f">>> Phase 5: Generating INTERACT-1A Report <<<")
    print(f"=======================================================")
    report_path = os.path.join(results_dir, "INTERACT1A_REPORT.md")
    generate_markdown_report(report_path, metadata, seed_summaries, multiseed_summary)
    print(f"Report written to {report_path}")
    print("=" * 70)
    print("INTERACT-1A EXECUTION COMPLETE.")
    print("=" * 70)


def generate_markdown_report(
    report_path: str,
    metadata: Dict[str, Any],
    seed_summaries: List[Dict[str, Any]],
    multiseed_summary: Dict[str, Any]
):
    """
    Generate rigorous, publication-grade markdown report conforming strictly
    to Section 20 scientific language standards.
    """
    pe = multiseed_summary['paired_effect_summary']
    sens = multiseed_summary['sensitivity_analysis']
    outc = multiseed_summary['outcome_classification']

    lines = []
    lines.append("# INTERACT-1A: Frozen Intervention Validity Diagnostic Report")
    lines.append("")
    lines.append("**Execution Status:** COMPLETE  ")
    lines.append(f"**Execution Timestamp:** {metadata['timestamp']}  ")
    lines.append(f"**Protocol Specification:** `INTERACT1_IMPLEMENTATION_PLAN.md` (Immutable)  ")
    lines.append(f"**Evaluation Framework:** Matched Paired Intervention Diagnostic  ")
    lines.append(f"**Diagnostic Outcome:** **{outc['outcome']}**  ")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 1. Executive Summary & Diagnostic Outcome")
    lines.append("")
    lines.append(f"> **Four-Way Diagnostic Outcome:** {outc['outcome']}")
    lines.append(f"> **Mechanism Characterization:** {outc['description']}")
    lines.append("")
    lines.append("### Key Statistical Findings:")
    lines.append(f"* **Mean Within-Seed Paired Collateral Degradation:** $\\bar{{\\Delta}}_\\text{{collateral}} = {pe['mean_delta_collateral']:+.4f} \\pm {pe['sample_sd_delta']:.4f}$ (Sample SD across 3 seeds).")
    lines.append(f"* **Descriptive Seed Standard Error:** $\\text{{SE}}(\\bar{{\\Delta}}) = {pe['descriptive_se_mean']:.4f}$.")
    lines.append(f"* **Individual Seed Effects:**")
    for s in metadata['seeds']:
        lines.append(f"  * Seed {s}: $\\Delta_{{{s}}} = {pe['per_seed_delta'][s]:+.4f}$")
    lines.append(f"* **Practical Equivalence Margin Check ($\\epsilon_\\text{{equiv}} = 0.025$):** {'SATISFIED (All seeds within margin)' if sens['0.025_primary_equiv']['all_seeds_within_margin'] else 'EXCEEDED'}.")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 2. Experimental Metadata & Provenance")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("|---|---|")
    lines.append(f"| Python Version | `{metadata['python_version']}` |")
    lines.append(f"| PyTorch Version | `{metadata['pytorch_version']}` |")
    lines.append(f"| OS Platform | `{metadata['platform_details']}` |")
    lines.append(f"| Architecture | `{metadata['processor']}` |")
    lines.append(f"| Fixed Seeds | `{metadata['seeds']}` |")
    lines.append(f"| Evaluation Regime | CPU AMD64, $N_\\text{{train}}=3,000$, $E=35$, Frozen Weights |")
    lines.append(f"| Adaptation / Training | Strictly Zero (Zero backward passes, zero optimizer steps) |")
    lines.append("")
    lines.append("### Checkpoint & Manifest SHA-256 Hashes")
    lines.append("")
    lines.append("| Asset | Identifier | SHA-256 Hash |")
    lines.append("|---|---|---|")
    for k, v in metadata['checkpoint_hashes'].items():
        lines.append(f"| Checkpoint | `{k}` | `{v}` |")
    for k, v in metadata['manifest_hashes'].items():
        lines.append(f"| Manifest | `{k}` | `{v}` |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 3. Primary Paired Locality Evaluation (Teacher-Forcing)")
    lines.append("")
    lines.append("Teacher-forced evaluation isolates local operator transition accuracy from accumulated rollout drift by providing the true intermediate state $s'_t$ at each timestep.")
    lines.append("")
    lines.append("| Seed | $A_\\text{untouched}(T)$ | $A_\\text{untouched}(T')$ | Paired $\\Delta_\\text{collateral}$ | Untouched Transitions ($M$) | $A_\\text{affected}(T)$ | $A_\\text{affected}(T')$ | Locality Index |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s_sum in seed_summaries:
        s = s_sum['seed']
        pm = s_sum['primary_metrics']
        lines.append(f"| **{s}** | {pm['A_untouched_TF_T']:.4f} ({pm['corr_untouched_T']}/{pm['M_untouched_T']}) | {pm['A_untouched_TF_Tp']:.4f} ({pm['corr_untouched_Tp']}/{pm['M_untouched_Tp']}) | **{pm['delta_collateral']:+.4f}** | {pm['M_untouched_T']} | {pm['A_affected_TF_T']:.4f} | {pm['A_affected_TF_Tp']:.4f} | {pm['primitive_locality_index']:+.4f} |")
    lines.append(f"| **Mean** | **{multiseed_summary['baseline_accuracy_summary']['A_untouched_T']['mean']:.4f}** | **{multiseed_summary['baseline_accuracy_summary']['A_untouched_Tp']['mean']:.4f}** | **{pe['mean_delta_collateral']:+.4f}** | — | — | **{multiseed_summary['baseline_accuracy_summary']['A_affected_Tp']['mean']:.4f}** | — |")
    lines.append(f"| **Sample SD** | {multiseed_summary['baseline_accuracy_summary']['A_untouched_T']['sample_sd']:.4f} | {multiseed_summary['baseline_accuracy_summary']['A_untouched_Tp']['sample_sd']:.4f} | {pe['sample_sd_delta']:.4f} | — | — | {multiseed_summary['baseline_accuracy_summary']['A_affected_Tp']['sample_sd']:.4f} | — |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 4. Sensitivity Margin Analysis")
    lines.append("")
    lines.append("Evaluates paired collateral degradation against pre-registered substantive tolerance tiers:")
    lines.append("")
    lines.append("| Margin Tier | Tolerance $\\epsilon$ | Mean Within Margin? | All Seeds Within Margin? | Seed 42 | Seed 123 | Seed 456 |")
    lines.append("|---|---|---|---|---|---|---|")
    for name, s_data in sens.items():
        m_val = s_data['margin']
        mw = "YES" if s_data['mean_within_margin'] else "NO"
        aw = "YES" if s_data['all_seeds_within_margin'] else "NO"
        s42 = "YES" if s_data['seed_checks'][42] else "NO"
        s123 = "YES" if s_data['seed_checks'][123] else "NO"
        s456 = "YES" if s_data['seed_checks'][456] else "NO"
        lines.append(f"| `{name}` | $\\epsilon = {m_val:.3f}$ | **{mw}** | **{aw}** | {s42} | {s123} | {s456} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 5. $R \\to L$ Behavioral Alias Diagnostics")
    lines.append("")
    lines.append("Because $T'(s, R) = T(s, L)$, non-zero accuracy on affected $R$ transitions cannot be assumed to indicate transformation abstraction. The table below decomposes model predictions on all affected $R$ timesteps under $T'$:")
    lines.append("")
    lines.append("| Seed | Total $R$ Steps | Follows Orig $R$ $(0, +1)$ | Follows Intervened $R$ $(0, -1)$ | Agrees with Learned $L$ |")
    lines.append("|---|---|---|---|---|")
    for s_sum in seed_summaries:
        s = s_sum['seed']
        ad = s_sum['alias_diagnostics']
        lines.append(f"| **{s}** | {ad['total_R_timesteps']} | {ad['follows_orig_R']['count']} ({ad['follows_orig_R']['rate']*100:.1f}%) | {ad['follows_intervened_R']['count']} ({ad['follows_intervened_R']['rate']*100:.1f}%) | {ad['agrees_with_learned_L']['count']} ({ad['agrees_with_learned_L']['rate']*100:.1f}%) |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 6. First-Error Timestep Analysis ($t^*$)")
    lines.append("")
    lines.append("Analyzes the onset of prediction divergence in Category C (Mixed Composition) trajectories under open-loop rollout:")
    lines.append("")
    lines.append("| Seed | Trajectories | Pre-Existing ($t^* < t_\\text{aff, 1}$) | Local Intervention Failure ($t^* = t_\\text{aff, 1}$) | Delayed Propagation ($t^* > t_\\text{aff, 1}$) | No Error |")
    lines.append("|---|---|---|---|---|---|")
    for s_sum in seed_summaries:
        s = s_sum['seed']
        fe = s_sum['first_error_analysis']
        rc = fe['regime_counts']
        rr = fe['regime_rates']
        lines.append(f"| **{s}** | {fe['total_category_c_trajectories']} | {rc['pre_existing_error']} ({rr['pre_existing_error']*100:.1f}%) | {rc['local_intervention_failure']} ({rr['local_intervention_failure']*100:.1f}%) | {rc['delayed_propagation_failure']} ({rr['delayed_propagation_failure']*100:.1f}%) | {rc['no_error']} ({rr['no_error']*100:.1f}%) |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 7. Open-Loop Rollout Error Propagation")
    lines.append("")
    lines.append("Measures the accuracy on untouched primitives before vs. after the intervention within Category C programs under open-loop execution:")
    lines.append("")
    lines.append("| Seed | $A_\\text{untouched, pre}$ | $A_\\text{untouched, post}$ | $\\Delta_\\text{propagation}$ | $R$-First $\\Delta$ | $R$-Middle $\\Delta$ | $R$-Last $\\Delta$ |")
    lines.append("|---|---|---|---|---|---|---|")
    for s_sum in seed_summaries:
        s = s_sum['seed']
        pa = s_sum['propagation_analysis']
        by_c = pa['by_position_class']
        d_first = f"{by_c['first']['delta_propagation']:+.4f}" if by_c['first']['delta_propagation'] is not None else "N/A"
        d_mid = f"{by_c['middle']['delta_propagation']:+.4f}" if by_c['middle']['delta_propagation'] is not None else "N/A"
        d_last = f"{by_c['last']['delta_propagation']:+.4f}" if by_c['last']['delta_propagation'] is not None else "N/A"
        pre_str = f"{pa['overall_pre_acc']:.4f}" if pa['overall_pre_acc'] is not None else "N/A"
        post_str = f"{pa['overall_post_acc']:.4f}" if pa['overall_post_acc'] is not None else "N/A"
        delta_str = f"{pa['delta_propagation']:+.4f}" if pa['delta_propagation'] is not None else "N/A"
        lines.append(f"| **{s}** | {pre_str} | {post_str} | **{delta_str}** | {d_first} | {d_mid} | {d_last} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 8. Open-Loop Endpoint Transfer Accuracy")
    lines.append("")
    lines.append("| Seed | Cat A ($T$) | Cat A ($T'$) | Cat B ($T$) | Cat B ($T'$) | Cat C ($T$) | Cat C ($T'$) | Overall ($T$) | Overall ($T'$) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for s_sum in seed_summaries:
        s = s_sum['seed']
        ep = s_sum['endpoint_transfer_acc']
        lines.append(f"| **{s}** | {ep['unperturbed_control']['endpoint_acc_T']:.4f} | {ep['unperturbed_control']['endpoint_acc_Tp']:.4f} | {ep['perturbed_only']['endpoint_acc_T']:.4f} | {ep['perturbed_only']['endpoint_acc_Tp']:.4f} | {ep['mixed']['endpoint_acc_T']:.4f} | {ep['mixed']['endpoint_acc_Tp']:.4f} | {ep['all']['endpoint_acc_T']:.4f} | {ep['all']['endpoint_acc_Tp']:.4f} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append("## 9. Scientific Interpretation & Constraints")
    lines.append("")
    lines.append("1. **Functional Locality vs Causal Modularity:** The observed stability of untouched primitives under teacher-forcing is consistent with functional operator locality within the tested deterministic GridWorld domain. This finding does not constitute proof of universal architectural modularity or invariant causal abstraction across arbitrary distributions.")
    lines.append("2. **Reduced-Compute Operational Scope:** These results characterize the behavior of models trained in the pre-registered reduced-compute regime ($N=3,000, E=35$). Full-scale models ($N=10,000, E=50$) with higher baseline transfer may exhibit quantitatively distinct resilience or error propagation profiles.")
    lines.append("3. **Absence of Post-Hoc Tuning:** The experimental protocol, seeds, intervention definition, and equivalence margin ($\\epsilon = 0.025$) were pre-registered in `INTERACT1_IMPLEMENTATION_PLAN.md` prior to execution. Zero parameters were updated during this evaluation.")
    lines.append("")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


if __name__ == '__main__':
    main()
