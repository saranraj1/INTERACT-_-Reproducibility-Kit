"""
Multi-Seed Validation & Statistical Aggregation (Ninth Task).
Executes experiments across multiple seeds (e.g. 42, 123, 456) and computes mean +/- std.
"""

import os
import sys
import argparse
import json
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from scripts.run_gridworld_experiment import run_experiment


def _sample_std(values: list) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def aggregate_seeds(alpha: float, seeds: list, results_dir: str):
    alpha_tag = f"alpha{int(alpha*100):03d}"
    method_data = {}
    primitiveness_data = []

    for seed in seeds:
        filename = f"gridworld_{alpha_tag}_seed{seed}.json"
        filepath = os.path.join(results_dir, filename)
        if not os.path.exists(filepath):
            print(f"Warning: Result file {filepath} not found!")
            continue

        with open(filepath, 'r') as f:
            data = json.load(f)

        if 'neo_primitiveness' in data:
            primitiveness_data.append(data['neo_primitiveness'])

        for method, metrics in data.get('methods', {}).items():
            if method not in method_data:
                method_data[method] = {
                    'id_self_ex': [], 'id_transf': [],
                    'comp_self_ex': [], 'comp_transf': [],
                    'length_self_ex': [], 'length_transf': []
                }
            for k in method_data[method]:
                val = metrics.get(k)
                if val is not None:
                    method_data[method][k].append(val)

    print("\n" + "=" * 70)
    print(f"MULTI-SEED STATISTICAL SUMMARY (alpha = {alpha:.2f}, Seeds = {seeds})")
    print("=" * 70)
    if primitiveness_data:
        p_mean = np.mean(primitiveness_data)
        p_std = _sample_std(primitiveness_data)
        print(f"Action Primitiveness: {p_mean:.3f} +/- {p_std:.3f}")

    print("-" * 70)
    print(f"{'Method':15s} | {'In-Dist Transf':16s} | {'Comp OOD Transf':16s} | {'Length OOD Transf':16s}")
    print("-" * 70)

    summary_results = {
        'alpha': alpha,
        'seeds': seeds,
        'std_ddof': 1,
        'primitiveness_mean': float(np.mean(primitiveness_data)) if primitiveness_data else None,
        'primitiveness_std': _sample_std(primitiveness_data) if primitiveness_data else None,
        'methods': {}
    }

    for method, metrics in method_data.items():
        summary_results['methods'][method] = {}
        for k, v in metrics.items():
            if v:
                m_val = float(np.mean(v))
                s_val = _sample_std(v)
                summary_results['methods'][method][f"{k}_mean"] = m_val
                summary_results['methods'][method][f"{k}_std"] = s_val

        id_t = f"{np.mean(metrics['id_transf']):.3f} +/- {_sample_std(metrics['id_transf']):.3f}" if metrics['id_transf'] else "N/A"
        comp_t = f"{np.mean(metrics['comp_transf']):.3f} +/- {_sample_std(metrics['comp_transf']):.3f}" if metrics['comp_transf'] else "N/A"
        len_t = f"{np.mean(metrics['length_transf']):.3f} +/- {_sample_std(metrics['length_transf']):.3f}" if metrics['length_transf'] else "N/A"
        print(f"{method:15s} | {id_t:16s} | {comp_t:16s} | {len_t:16s}")

    print("=" * 70)

    # Save summary
    summary_file = os.path.join(results_dir, f"gridworld_{alpha_tag}_multiseed_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary_results, f, indent=2)
    print(f"Saved multi-seed summary to {summary_file}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456])
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--samples', type=int, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()
    results_dir = args.output_dir if args.output_dir else os.path.join(repo_root, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Load alpha from config
    import yaml
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    alpha = float(cfg['alpha'])
    alpha_tag = f"alpha{int(alpha*100):03d}"

    for seed in args.seeds:
        out_file = os.path.join(results_dir, f"gridworld_{alpha_tag}_seed{seed}.json")
        if os.path.exists(out_file):
            print(f"\n>>> Seed {seed} already computed at {out_file}, skipping execution <<<", flush=True)
            continue
        print(f"\n>>> Running multi-seed iteration: Seed {seed} <<<", flush=True)
        run_experiment(
            args.config,
            override_epochs=args.epochs,
            override_samples=args.samples,
            seed_override=seed,
            output_dir=results_dir,
        )

    aggregate_seeds(alpha, args.seeds, results_dir)


if __name__ == '__main__':
    main()
