"""
INTERACT-1A Metric Computation and Analysis Engine.
Calculates all pre-registered metrics from raw transition and trajectory records:
- Primary paired metric: within-seed collateral degradation Delta_collateral,s
- Sensitivity analysis across margins: 0.010, 0.025 (epsilon_equiv), 0.050
- R -> L alias diagnostics
- First-error analysis (t*)
- Open-loop error propagation (Delta_propagation)
- Four-way outcome classification (Outcome A, B, C, D)
"""

from typing import List, Dict, Any
import numpy as np


def compute_seed_metrics(
    tf_records: List[Dict[str, Any]],
    trajectory_records: List[Dict[str, Any]],
    seed: int
) -> Dict[str, Any]:
    """
    Compute full suite of metrics for a single seed.
    """
    # -------------------------------------------------------------
    # 1. PRIMARY METRICS: Teacher-Forced Untouched and Affected Transitions
    # -------------------------------------------------------------
    # Condition T records
    tf_T = [r for r in tf_records if r['condition'] == 'T']
    # Condition T' records
    tf_Tp = [r for r in tf_records if r['condition'] == 'T_prime']

    # Untouched transitions (primitive != 'R')
    untouched_T = [r for r in tf_T if not r['is_affected']]
    untouched_Tp = [r for r in tf_Tp if not r['is_affected']]

    # Affected transitions (primitive == 'R')
    affected_T = [r for r in tf_T if r['is_affected']]
    affected_Tp = [r for r in tf_Tp if r['is_affected']]

    m_untouched_T = len(untouched_T)
    corr_untouched_T = sum(1 for r in untouched_T if r['correctness'])
    acc_untouched_T = float(corr_untouched_T) / max(1, m_untouched_T)

    m_untouched_Tp = len(untouched_Tp)
    corr_untouched_Tp = sum(1 for r in untouched_Tp if r['correctness'])
    acc_untouched_Tp = float(corr_untouched_Tp) / max(1, m_untouched_Tp)

    # Within-seed paired collateral degradation
    delta_collateral = acc_untouched_T - acc_untouched_Tp

    # Affected accuracy
    m_affected_T = len(affected_T)
    corr_affected_T = sum(1 for r in affected_T if r['correctness'])
    acc_affected_T = float(corr_affected_T) / max(1, m_affected_T)

    m_affected_Tp = len(affected_Tp)
    corr_affected_Tp = sum(1 for r in affected_Tp if r['correctness'])
    acc_affected_Tp = float(corr_affected_Tp) / max(1, m_affected_Tp)

    # Primitive Locality Index: E_aff - E_untouched under T'
    err_affected_Tp = 1.0 - acc_affected_Tp
    err_untouched_Tp = 1.0 - acc_untouched_Tp
    primitive_locality_index = err_affected_Tp - err_untouched_Tp

    # Category breakdowns for Teacher-Forced untouched accuracy
    cat_breakdown = {}
    for cat in ['unperturbed_control', 'perturbed_only', 'mixed']:
        cat_u_T = [r for r in untouched_T if r['category'] == cat]
        cat_u_Tp = [r for r in untouched_Tp if r['category'] == cat]
        cat_a_T = [r for r in affected_T if r['category'] == cat]
        cat_a_Tp = [r for r in affected_Tp if r['category'] == cat]

        cat_breakdown[cat] = {
            'untouched_T_acc': float(sum(1 for r in cat_u_T if r['correctness'])) / max(1, len(cat_u_T)) if cat_u_T else None,
            'untouched_Tp_acc': float(sum(1 for r in cat_u_Tp if r['correctness'])) / max(1, len(cat_u_Tp)) if cat_u_Tp else None,
            'untouched_count': len(cat_u_T),
            'affected_T_acc': float(sum(1 for r in cat_a_T if r['correctness'])) / max(1, len(cat_a_T)) if cat_a_T else None,
            'affected_Tp_acc': float(sum(1 for r in cat_a_Tp if r['correctness'])) / max(1, len(cat_a_Tp)) if cat_a_Tp else None,
            'affected_count': len(cat_a_T)
        }

    # -------------------------------------------------------------
    # 2. R -> L ALIAS DIAGNOSTICS (Condition T', Affected R transitions)
    # -------------------------------------------------------------
    alias_records = [r for r in tf_Tp if r['primitive'] == 'R']
    total_r_steps = len(alias_records)

    follows_orig_r_count = sum(1 for r in alias_records if r.get('alias_follows_orig_R', False))
    follows_inter_r_count = sum(1 for r in alias_records if r.get('alias_follows_inter_R', False))
    agrees_learned_l_count = sum(1 for r in alias_records if r.get('alias_agrees_learned_L', False))

    alias_diagnostics = {
        'total_R_timesteps': total_r_steps,
        'follows_orig_R': {
            'count': follows_orig_r_count,
            'rate': float(follows_orig_r_count) / max(1, total_r_steps)
        },
        'follows_intervened_R': {
            'count': follows_inter_r_count,
            'rate': float(follows_inter_r_count) / max(1, total_r_steps)
        },
        'agrees_with_learned_L': {
            'count': agrees_learned_l_count,
            'rate': float(agrees_learned_l_count) / max(1, total_r_steps)
        }
    }

    # -------------------------------------------------------------
    # 3. FIRST-ERROR ANALYSIS (Category C Mixed trajectories under T')
    # -------------------------------------------------------------
    cat_c_trajs = [t for t in trajectory_records if t['category'] == 'mixed']
    n_cat_c = len(cat_c_trajs)

    regimes = {
        'pre_existing_error': 0,
        'local_intervention_failure': 0,
        'delayed_propagation_failure': 0,
        'no_error': 0
    }
    delta_t_star_values = []

    for t in cat_c_trajs:
        regime = t['failure_regime']
        regimes[regime] = regimes.get(regime, 0) + 1
        if t['delta_t_star'] is not None:
            delta_t_star_values.append(t['delta_t_star'])

    first_error_analysis = {
        'total_category_c_trajectories': n_cat_c,
        'regime_counts': regimes,
        'regime_rates': {k: float(v) / max(1, n_cat_c) for k, v in regimes.items()},
        'delta_t_star': {
            'mean': float(np.mean(delta_t_star_values)) if delta_t_star_values else None,
            'std': float(np.std(delta_t_star_values)) if delta_t_star_values else None,
            'values': delta_t_star_values
        }
    }

    # -------------------------------------------------------------
    # 4. OPEN-LOOP ERROR PROPAGATION (Category C Mixed trajectories)
    # -------------------------------------------------------------
    # Pre vs Post untouched accuracy in open loop
    total_pre_corr = sum(t['ol_untouched_pre_correct'] for t in cat_c_trajs)
    total_pre_n = sum(t['ol_untouched_pre_total'] for t in cat_c_trajs)
    total_post_corr = sum(t['ol_untouched_post_correct'] for t in cat_c_trajs)
    total_post_n = sum(t['ol_untouched_post_total'] for t in cat_c_trajs)

    acc_pre = float(total_pre_corr) / max(1, total_pre_n) if total_pre_n > 0 else None
    acc_post = float(total_post_corr) / max(1, total_post_n) if total_post_n > 0 else None
    delta_prop = (acc_pre - acc_post) if (acc_pre is not None and acc_post is not None) else None

    # Stratified by R position class
    propagation_by_class = {}
    for r_cls in ['first', 'middle', 'last']:
        cls_trajs = [t for t in cat_c_trajs if t['R_position_class'] == r_cls]
        c_pre_corr = sum(t['ol_untouched_pre_correct'] for t in cls_trajs)
        c_pre_n = sum(t['ol_untouched_pre_total'] for t in cls_trajs)
        c_post_corr = sum(t['ol_untouched_post_correct'] for t in cls_trajs)
        c_post_n = sum(t['ol_untouched_post_total'] for t in cls_trajs)

        cls_pre_acc = float(c_pre_corr) / max(1, c_pre_n) if c_pre_n > 0 else None
        cls_post_acc = float(c_post_corr) / max(1, c_post_n) if c_post_n > 0 else None
        cls_delta = (cls_pre_acc - cls_post_acc) if (cls_pre_acc is not None and cls_post_acc is not None) else None

        propagation_by_class[r_cls] = {
            'count': len(cls_trajs),
            'pre_acc': cls_pre_acc,
            'pre_n': c_pre_n,
            'post_acc': cls_post_acc,
            'post_n': c_post_n,
            'delta_propagation': cls_delta
        }

    propagation_analysis = {
        'overall_pre_acc': acc_pre,
        'overall_pre_n': total_pre_n,
        'overall_post_acc': acc_post,
        'overall_post_n': total_post_n,
        'delta_propagation': delta_prop,
        'by_position_class': propagation_by_class
    }

    # -------------------------------------------------------------
    # 5. OPEN-LOOP ENDPOINT TRANSFER ACCURACY
    # -------------------------------------------------------------
    endpoint_acc = {}
    for cat in ['unperturbed_control', 'perturbed_only', 'mixed', 'all']:
        trajs = trajectory_records if cat == 'all' else [t for t in trajectory_records if t['category'] == cat]
        n_t = len(trajs)
        corr_T = sum(1 for t in trajs if t['ol_endpoint_corr_T'])
        corr_Tp = sum(1 for t in trajs if t['ol_endpoint_corr_T_prime'])

        endpoint_acc[cat] = {
            'count': n_t,
            'endpoint_acc_T': float(corr_T) / max(1, n_t),
            'endpoint_acc_Tp': float(corr_Tp) / max(1, n_t),
            'endpoint_delta': (float(corr_T) - float(corr_Tp)) / max(1, n_t)
        }

    return {
        'seed': seed,
        'primary_metrics': {
            'A_untouched_TF_T': acc_untouched_T,
            'A_untouched_TF_Tp': acc_untouched_Tp,
            'delta_collateral': delta_collateral,
            'M_untouched_T': m_untouched_T,
            'M_untouched_Tp': m_untouched_Tp,
            'corr_untouched_T': corr_untouched_T,
            'corr_untouched_Tp': corr_untouched_Tp,
            'A_affected_TF_T': acc_affected_T,
            'A_affected_TF_Tp': acc_affected_Tp,
            'M_affected_T': m_affected_T,
            'M_affected_Tp': m_affected_Tp,
            'primitive_locality_index': primitive_locality_index
        },
        'category_breakdown': cat_breakdown,
        'alias_diagnostics': alias_diagnostics,
        'first_error_analysis': first_error_analysis,
        'propagation_analysis': propagation_analysis,
        'endpoint_transfer_acc': endpoint_acc
    }


def aggregate_multiseed_results(
    seed_summaries: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Compute cross-seed statistics across seeds 42, 123, 456.
    Evaluates sensitivity margins and 4-way outcome framework.
    """
    seeds = [s['seed'] for s in seed_summaries]
    deltas = [s['primary_metrics']['delta_collateral'] for s in seed_summaries]
    u_acc_T = [s['primary_metrics']['A_untouched_TF_T'] for s in seed_summaries]
    u_acc_Tp = [s['primary_metrics']['A_untouched_TF_Tp'] for s in seed_summaries]
    aff_acc_Tp = [s['primary_metrics']['A_affected_TF_Tp'] for s in seed_summaries]

    mean_delta = float(np.mean(deltas))
    sample_sd_delta = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    se_mean_delta = sample_sd_delta / np.sqrt(len(deltas))

    # Sensitivity Analysis across margins
    margins = {
        '0.010_strict': 0.010,
        '0.025_primary_equiv': 0.025,
        '0.050_relaxed': 0.050
    }
    sensitivity = {}
    for name, eps in margins.items():
        all_seeds_within = all(abs(d) <= eps for d in deltas)
        mean_within = (abs(mean_delta) <= eps)
        sensitivity[name] = {
            'margin': eps,
            'mean_within_margin': bool(mean_within),
            'all_seeds_within_margin': bool(all_seeds_within),
            'seed_checks': {s['seed']: bool(abs(d) <= eps) for s, d in zip(seed_summaries, deltas)}
        }

    # 4-Way Diagnostic Outcome Classification
    # Outcome A: |mean_delta| <= 0.025 and all seeds |d| <= 0.025
    # Outcome B: |mean_delta| > 0.025 consistently across seeds
    # Outcome C: unexpected affected-step resilience (aff_acc_Tp substantially > 0.25)
    # Outcome D: high seed heterogeneity (contradictory mechanisms across seeds)
    eps_primary = 0.025
    if any(a > 0.25 for a in aff_acc_Tp):
        outcome = "Outcome C (Unexpected Resilience / Alias-Compatible Behavior)"
        outcome_desc = "Affected-step performance remains substantially above expected failure; requires R->L alias decomposition."
    elif all(abs(d) <= eps_primary for d in deltas) and abs(mean_delta) <= eps_primary:
        outcome = "Outcome A (Localized Functional Preservation)"
        outcome_desc = "Teacher-forced untouched-operator collateral degradation remains within practical equivalence margin (0.025) across all seeds."
    elif all(abs(d) > eps_primary for d in deltas) and abs(mean_delta) > eps_primary:
        outcome = "Outcome B (Non-Local Functional Degradation)"
        outcome_desc = "Teacher-forced untouched-operator collateral degradation consistently exceeds practical equivalence margin (0.025) across seeds."
    else:
        outcome = "Outcome D (Seed Heterogeneity / Inconclusive)"
        outcome_desc = "Seeds exhibit qualitatively contradictory behavior across the practical equivalence margin."

    return {
        'seeds': seeds,
        'paired_effect_summary': {
            'per_seed_delta': {s: d for s, d in zip(seeds, deltas)},
            'mean_delta_collateral': mean_delta,
            'sample_sd_delta': sample_sd_delta,
            'descriptive_se_mean': se_mean_delta
        },
        'baseline_accuracy_summary': {
            'A_untouched_T': {
                'per_seed': {s: a for s, a in zip(seeds, u_acc_T)},
                'mean': float(np.mean(u_acc_T)),
                'sample_sd': float(np.std(u_acc_T, ddof=1)) if len(u_acc_T) > 1 else 0.0
            },
            'A_untouched_Tp': {
                'per_seed': {s: a for s, a in zip(seeds, u_acc_Tp)},
                'mean': float(np.mean(u_acc_Tp)),
                'sample_sd': float(np.std(u_acc_Tp, ddof=1)) if len(u_acc_Tp) > 1 else 0.0
            },
            'A_affected_Tp': {
                'per_seed': {s: a for s, a in zip(seeds, aff_acc_Tp)},
                'mean': float(np.mean(aff_acc_Tp)),
                'sample_sd': float(np.std(aff_acc_Tp, ddof=1)) if len(aff_acc_Tp) > 1 else 0.0
            }
        },
        'sensitivity_analysis': sensitivity,
        'outcome_classification': {
            'outcome': outcome,
            'description': outcome_desc
        }
    }
