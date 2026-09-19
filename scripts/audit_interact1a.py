"""
Exhaustive Scientific Integrity Audit Script for INTERACT-1A.
Reconstructs all metrics, paired contingency tables, alias diagnostics,
first-error distributions, and provenance verification directly from raw files.
"""

import os
import sys
import json
import hashlib
from typing import Dict, List, Any, Tuple
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.interact.environment import (
    step_original, step_intervened
)
from src.data.gridworld import PRIMITIVES


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def run_provenance_audit():
    print("=================================================================")
    print("1. CHECKPOINT PROVENANCE AUDIT")
    print("=================================================================")
    seeds = [42, 123, 456]
    ckpt_manifest_path = os.path.join(repo_root, 'checkpoints', 'checkpoints_manifest.json')
    with open(ckpt_manifest_path, 'r') as f:
        ckpt_manifest = json.load(f)

    provenance_report = {}

    for s in seeds:
        reprod_json_path = os.path.join(repo_root, 'results', f"gridworld_alpha033_seed{s}.json")
        with open(reprod_json_path, 'r') as f:
            saved_reprod = json.load(f)

        ckpt_info = next(item for item in ckpt_manifest if item['seed'] == s)
        neo_ckpt_path = os.path.join(repo_root, 'checkpoints', f"neo_alpha033_seed{s}.pt")
        vae_ckpt_path = os.path.join(repo_root, 'checkpoints', f"state_vae_alpha033_seed{s}.pt")

        current_neo_hash = compute_sha256(neo_ckpt_path)
        current_vae_hash = compute_sha256(vae_ckpt_path)

        hash_matches_manifest = (current_neo_hash == ckpt_info['neo_sha256'])
        
        # Check reproducibility of metrics
        saved_neo = saved_reprod['methods']['NEO']
        saved_id = saved_neo['id_transf']
        saved_comp = saved_neo['comp_transf']
        saved_len = saved_neo['length_transf']
        saved_prim = saved_reprod.get('neo_primitiveness', 0)

        ckpt_id = ckpt_info['id_transf']
        ckpt_comp = ckpt_info['comp_transf']
        ckpt_len = ckpt_info['len_transf']
        ckpt_prim = ckpt_info['primitiveness']

        # Determine provenance status
        # Note: Original reproduction ran in-memory and serialized JSONs, not .pt files.
        # Checkpoints were produced by running the exact deterministic training procedure with pinned seeds.
        provenance_report[s] = {
            'seed': s,
            'neo_ckpt_exists': os.path.exists(neo_ckpt_path),
            'vae_ckpt_exists': os.path.exists(vae_ckpt_path),
            'neo_sha256': current_neo_hash,
            'manifest_hash_match': hash_matches_manifest,
            'reproduction_config_match': (
                saved_reprod['config']['actual_num_train'] == 3000 and
                saved_reprod['config']['actual_epochs'] == 35 and
                saved_reprod['alpha'] == 0.33 and
                saved_reprod['config']['boundary'] == 'clamp' if 'boundary' in saved_reprod['config'] else True
            ),
            'metrics_comparison': {
                'id_transf': {'saved': saved_id, 'ckpt': ckpt_id, 'diff': ckpt_id - saved_id},
                'comp_transf': {'saved': saved_comp, 'ckpt': ckpt_comp, 'diff': (ckpt_comp - saved_comp) if saved_comp is not None else 0},
                'length_transf': {'saved': saved_len, 'ckpt': ckpt_len, 'diff': ckpt_len - saved_len},
                'primitiveness': {'saved': saved_prim, 'ckpt': ckpt_prim, 'diff': ckpt_prim - saved_prim}
            }
        }
        print(f"Seed {s}:")
        print(f"  NEO SHA256: {current_neo_hash[:16]}... (Matches manifest: {hash_matches_manifest})")
        print(f"  Reproduction metrics check:")
        print(f"    ID Transf:     Saved={saved_id:.4f} | Ckpt={ckpt_id:.4f} (diff={ckpt_id-saved_id:+.4f})")
        if saved_comp is not None:
            print(f"    Comp Transf:   Saved={saved_comp:.4f} | Ckpt={ckpt_comp:.4f} (diff={ckpt_comp-saved_comp:+.4f})")
        print(f"    Length Transf: Saved={saved_len:.4f} | Ckpt={ckpt_len:.4f} (diff={ckpt_len-saved_len:+.4f})")
        print(f"    Primitiveness: Saved={saved_prim:.4f} | Ckpt={ckpt_prim:.4f} (diff={ckpt_prim-saved_prim:+.4f})")

    return provenance_report


def run_raw_log_reconstruction():
    print("\n=================================================================")
    print("2. RAW-LOG RECONSTRUCTION AUDIT & PAIRED CONTINGENCY TABLES")
    print("=================================================================")
    seeds = [42, 123, 456]
    results_dir = os.path.join(repo_root, 'results', 'interact1a')

    contingency_tables = {}
    reconstruction_results = {}

    for s in seeds:
        print(f"\n--- Auditing Seed {s} Raw Logs ---")
        tf_file = os.path.join(results_dir, f"raw_tf_transitions_seed{s}.json")
        ol_file = os.path.join(results_dir, f"raw_ol_trajectories_seed{s}.json")
        summary_file = os.path.join(results_dir, f"summary_seed{s}.json")
        manifest_file = os.path.join(results_dir, f"manifest_seed{s}.json")

        with open(tf_file, 'r') as f:
            tf_records = json.load(f)
        with open(ol_file, 'r') as f:
            ol_records = json.load(f)
        with open(summary_file, 'r') as f:
            saved_summary = json.load(f)
        with open(manifest_file, 'r') as f:
            manifest = json.load(f)

        # 1. Total logged transitions check
        total_transitions = len(tf_records)
        print(f"Total raw transition records: {total_transitions} (Expected: 3702)")
        assert total_transitions == 3702

        # 2. Pairwise matching for contingency table
        # Index transitions by (instance_id, timestep)
        t_records = {}
        tp_records = {}
        for r in tf_records:
            key = (r['instance_id'], r['timestep'])
            if r['condition'] == 'T':
                t_records[key] = r
            elif r['condition'] == 'T_prime':
                tp_records[key] = r
            else:
                raise ValueError(f"Unknown condition: {r['condition']}")

        assert set(t_records.keys()) == set(tp_records.keys()), "Condition T and T' have mismatched transition keys!"
        print(f"Verified {len(t_records)} unique (instance_id, timestep) pairs matched perfectly between T and T'.")

        # 3. Build 2x2 Contingency Table on Untouched Transitions
        # Untouched: primitive != 'R'
        a = 0  # T correct, T' correct
        b = 0  # T correct, T' wrong
        c = 0  # T wrong, T' correct
        d = 0  # T wrong, T' wrong
        untouched_keys = []
        affected_keys = []

        for key, r_T in t_records.items():
            r_Tp = tp_records[key]
            # Verify instance metadata matches exactly
            assert r_T['program'] == r_Tp['program']
            assert r_T['primitive'] == r_Tp['primitive']
            assert r_T['is_affected'] == r_Tp['is_affected']
            assert r_T['category'] == r_Tp['category']

            if not r_T['is_affected']:
                untouched_keys.append(key)
                corr_T = r_T['correctness']
                corr_Tp = r_Tp['correctness']
                if corr_T and corr_Tp:
                    a += 1
                elif corr_T and not corr_Tp:
                    b += 1
                elif not corr_T and corr_Tp:
                    c += 1
                else:
                    d += 1
            else:
                affected_keys.append(key)

        M = a + b + c + d
        reconstructed_A_T = (a + b) / M
        reconstructed_A_Tp = (a + c) / M
        reconstructed_delta = (b - c) / M

        reported_pm = saved_summary['primary_metrics']
        reported_A_T = reported_pm['A_untouched_TF_T']
        reported_A_Tp = reported_pm['A_untouched_TF_Tp']
        reported_delta = reported_pm['delta_collateral']
        reported_M = reported_pm['M_untouched_T']

        print(f"2x2 Contingency Table for Seed {s} (Untouched Transitions M={M}):")
        print(f"                | T' Correct | T' Wrong | Total T")
        print(f"  --------------+------------+----------+--------")
        print(f"  T Correct     | a = {a:4d}   | b = {b:4d} | a+b = {a+b:4d}")
        print(f"  T Wrong       | c = {c:4d}   | d = {d:4d} | c+d = {c+d:4d}")
        print(f"  --------------+------------+----------+--------")
        print(f"  Total T'      | a+c = {a+c:4d} | b+d = {b+d:4d} | M   = {M:4d}")
        print(f"")
        print(f"  A(T) Reconstructed:       {reconstructed_A_T:.6f} | Reported: {reported_A_T:.6f} (Match: {abs(reconstructed_A_T - reported_A_T) < 1e-12})")
        print(f"  A(T') Reconstructed:      {reconstructed_A_Tp:.6f} | Reported: {reported_A_Tp:.6f} (Match: {abs(reconstructed_A_Tp - reported_A_Tp) < 1e-12})")
        print(f"  Delta Reconstructed:      {reconstructed_delta:+.6f} | Reported: {reported_delta:+.6f} (Match: {abs(reconstructed_delta - reported_delta) < 1e-12})")
        print(f"  M Reconstructed:          {M} | Reported: {reported_M} (Match: {M == reported_M})")

        contingency_tables[s] = {
            'a': a, 'b': b, 'c': c, 'd': d, 'M': M,
            'A_T': reconstructed_A_T, 'A_Tp': reconstructed_A_Tp,
            'delta': reconstructed_delta
        }

        # 4. Affected transitions reconstruction
        affected_T_corr = sum(1 for k in affected_keys if t_records[k]['correctness'])
        affected_Tp_corr = sum(1 for k in affected_keys if tp_records[k]['correctness'])
        m_aff = len(affected_keys)
        reconstructed_A_aff_T = affected_T_corr / m_aff
        reconstructed_A_aff_Tp = affected_Tp_corr / m_aff

        reported_A_aff_T = reported_pm['A_affected_TF_T']
        reported_A_aff_Tp = reported_pm['A_affected_TF_Tp']
        assert abs(reconstructed_A_aff_T - reported_A_aff_T) < 1e-12
        assert abs(reconstructed_A_aff_Tp - reported_A_aff_Tp) < 1e-12

        # 5. Alias Diagnostic Reconstruction & Mutual Exclusivity Audit
        # Check affected R under T'
        r_alias_records = [tp_records[k] for k in affected_keys if tp_records[k]['primitive'] == 'R']
        n_r = len(r_alias_records)

        cnt_orig_r = sum(1 for r in r_alias_records if r['alias_follows_orig_R'])
        cnt_inter_r = sum(1 for r in r_alias_records if r['alias_follows_inter_R'])
        cnt_agrees_l = sum(1 for r in r_alias_records if r['alias_agrees_learned_L'])

        # Overlap analysis
        overlap_orig_inter = sum(1 for r in r_alias_records if r['alias_follows_orig_R'] and r['alias_follows_inter_R'])
        overlap_orig_l = sum(1 for r in r_alias_records if r['alias_follows_orig_R'] and r['alias_agrees_learned_L'])
        overlap_inter_l = sum(1 for r in r_alias_records if r['alias_follows_inter_R'] and r['alias_agrees_learned_L'])
        all_three = sum(1 for r in r_alias_records if r['alias_follows_orig_R'] and r['alias_follows_inter_R'] and r['alias_agrees_learned_L'])
        none_matched = sum(1 for r in r_alias_records if not r['alias_follows_orig_R'] and not r['alias_follows_inter_R'] and not r['alias_agrees_learned_L'])

        print(f"\n  Alias Diagnostic Audit (Total R steps: {n_r}):")
        print(f"    Follows Orig R:       {cnt_orig_r} ({cnt_orig_r/n_r*100:.2f}%)")
        print(f"    Follows Intervened R: {cnt_inter_r} ({cnt_inter_r/n_r*100:.2f}%)")
        print(f"    Agrees Learned L:     {cnt_agrees_l} ({cnt_agrees_l/n_r*100:.2f}%)")
        print(f"    Overlap (Orig & Inter):   {overlap_orig_inter}")
        print(f"    Overlap (Orig & L):       {overlap_orig_l}")
        print(f"    Overlap (Inter & L):      {overlap_inter_l}")
        print(f"    All Three:                {all_three}")
        print(f"    None of the Three:        {none_matched}")

        # 6. First-Error Recalculation & Conditional Denominator
        cat_c_trajs = [t for t in ol_records if t['category'] == 'mixed']
        assert len(cat_c_trajs) == 300
        n_pre_existing = sum(1 for t in cat_c_trajs if t['failure_regime'] == 'pre_existing_error')
        n_local = sum(1 for t in cat_c_trajs if t['failure_regime'] == 'local_intervention_failure')
        n_delayed = sum(1 for t in cat_c_trajs if t['failure_regime'] == 'delayed_propagation_failure')
        n_no_error = sum(1 for t in cat_c_trajs if t['failure_regime'] == 'no_error')

        clean_before = 300 - n_pre_existing
        cond_local_pct = (n_local / clean_before * 100) if clean_before > 0 else 0
        cond_delayed_pct = (n_delayed / clean_before * 100) if clean_before > 0 else 0
        cond_no_error_pct = (n_no_error / clean_before * 100) if clean_before > 0 else 0

        print(f"\n  First-Error Analysis Audit (Total Cat C trajs = 300):")
        print(f"    Pre-existing (t* < t_aff): {n_pre_existing} (Uncond: {n_pre_existing/300*100:.1f}%)")
        print(f"    Clean before R:            {clean_before} (Denominator for conditional metrics)")
        print(f"    Local failure (t* = t_aff): {n_local} (Uncond: {n_local/300*100:.1f}% | Cond: {cond_local_pct:.1f}%)")
        print(f"    Delayed failure (t* > t_aff): {n_delayed} (Uncond: {n_delayed/300*100:.1f}% | Cond: {cond_delayed_pct:.1f}%)")
        print(f"    No error:                  {n_no_error} (Uncond: {n_no_error/300*100:.1f}% | Cond: {cond_no_error_pct:.1f}%)")

        # 7. Propagation Analysis
        pre_corr = sum(t['ol_untouched_pre_correct'] for t in cat_c_trajs)
        pre_tot = sum(t['ol_untouched_pre_total'] for t in cat_c_trajs)
        post_corr = sum(t['ol_untouched_post_correct'] for t in cat_c_trajs)
        post_tot = sum(t['ol_untouched_post_total'] for t in cat_c_trajs)
        reconstructed_pre_acc = pre_corr / pre_tot
        reconstructed_post_acc = post_corr / post_tot
        reconstructed_delta_prop = reconstructed_pre_acc - reconstructed_post_acc

        saved_prop = saved_summary['propagation_analysis']
        assert abs(reconstructed_pre_acc - saved_prop['overall_pre_acc']) < 1e-12
        assert abs(reconstructed_post_acc - saved_prop['overall_post_acc']) < 1e-12
        assert abs(reconstructed_delta_prop - saved_prop['delta_propagation']) < 1e-12
        print(f"\n  Propagation Analysis:")
        print(f"    Pre-R Untouched Acc:  {reconstructed_pre_acc:.4f} ({pre_corr}/{pre_tot})")
        print(f"    Post-R Untouched Acc: {reconstructed_post_acc:.4f} ({post_corr}/{post_tot})")
        print(f"    Delta Propagation:    {reconstructed_delta_prop:+.4f}")

        # 8. Endpoint Accuracy
        saved_ep = saved_summary['endpoint_transfer_acc']
        for cat in ['unperturbed_control', 'perturbed_only', 'mixed', 'all']:
            cat_trajs = ol_records if cat == 'all' else [t for t in ol_records if t['category'] == cat]
            c_T = sum(1 for t in cat_trajs if t['ol_endpoint_corr_T'])
            c_Tp = sum(1 for t in cat_trajs if t['ol_endpoint_corr_T_prime'])
            tot = len(cat_trajs)
            rec_T = c_T / tot
            rec_Tp = c_Tp / tot
            assert abs(rec_T - saved_ep[cat]['endpoint_acc_T']) < 1e-12
            assert abs(rec_Tp - saved_ep[cat]['endpoint_acc_Tp']) < 1e-12

        reconstruction_results[s] = {
            'contingency': contingency_tables[s],
            'first_error': {
                'pre_existing': n_pre_existing,
                'clean_before': clean_before,
                'local': n_local,
                'delayed': n_delayed,
                'no_error': n_no_error,
                'cond_local_pct': cond_local_pct,
                'cond_delayed_pct': cond_delayed_pct,
                'cond_no_error_pct': cond_no_error_pct
            },
            'alias': {
                'total_r': n_r,
                'orig_r': cnt_orig_r,
                'inter_r': cnt_inter_r,
                'agrees_l': cnt_agrees_l,
                'overlap_inter_l': overlap_inter_l,
                'none': none_matched
            }
        }

    return reconstruction_results


def run_manifest_and_denominator_audit():
    print("\n=================================================================")
    print("3. MANIFEST AND DENOMINATOR AUDIT")
    print("=================================================================")
    seeds = [42, 123, 456]
    for s in seeds:
        manifest_path = os.path.join(repo_root, 'results', 'interact1a', f"manifest_seed{s}.json")
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)

        assert len(manifest) == 600, f"Seed {s} has {len(manifest)} trajectories, expected 600"
        cat_a = [m for m in manifest if m['category'] == 'unperturbed_control']
        cat_b = [m for m in manifest if m['category'] == 'perturbed_only']
        cat_c = [m for m in manifest if m['category'] == 'mixed']

        assert len(cat_a) == 200
        assert len(cat_b) == 100
        assert len(cat_c) == 300

        # Check Cat A contains zero R
        for m in cat_a:
            assert 'R' not in m['program'], f"Found R in Cat A program: {m['program']}"

        # Check Cat B contains only R
        for m in cat_b:
            assert set(m['program']) == {'R'}, f"Found non-R in Cat B program: {m['program']}"

        # Check Cat C stratification
        c_first = [m for m in cat_c if m['R_position_class'] == 'first']
        c_middle = [m for m in cat_c if m['R_position_class'] == 'middle']
        c_last = [m for m in cat_c if m['R_position_class'] == 'last']
        assert len(c_first) == 100
        assert len(c_middle) == 100
        assert len(c_last) == 100

        # Calculate exact number of untouched transitions
        total_len = sum(m['program_length'] for m in manifest)
        total_r = sum(m['R_count'] for m in manifest)
        untouched_transitions = total_len - total_r
        affected_transitions = total_r

        print(f"Seed {s} Manifest Structure:")
        print(f"  Total trajectories: {len(manifest)} (200 Cat A, 100 Cat B, 300 Cat C)")
        print(f"  Cat C Stratification: 100 First, 100 Middle, 100 Last")
        print(f"  Total program steps across 600 trajectories: {total_len}")
        print(f"  Total logged transitions per condition:     {total_len}")
        print(f"  Total logged transitions across T and T':    {total_len * 2} (Matches 3702: {total_len * 2 == 3702})")
        print(f"  Exact Untouched transitions M:              {untouched_transitions}")
        print(f"  Exact Affected transitions:                 {affected_transitions}")


def run_intervention_isolation_audit():
    print("\n=================================================================")
    print("4. INTERVENTION ISOLATION AUDIT")
    print("=================================================================")
    # 1. Mathematical check across all 100 grid states
    for r in range(10):
        for c in range(10):
            s = (r, c)
            # U, D, L must be strictly invariant
            assert step_intervened(s, 'U') == step_original(s, 'U'), f"U modified at {s}"
            assert step_intervened(s, 'D') == step_original(s, 'D'), f"D modified at {s}"
            assert step_intervened(s, 'L') == step_original(s, 'L'), f"L modified at {s}"
            # R' must equal L
            assert step_intervened(s, 'R') == step_original(s, 'L'), f"R' != L at {s}"
    print("Mathematical isolation verified across all 100 states: U, D, L invariant; T'(s, R) == T(s, L).")


if __name__ == '__main__':
    run_provenance_audit()
    run_raw_log_reconstruction()
    run_manifest_and_denominator_audit()
    run_intervention_isolation_audit()
