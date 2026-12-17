"""
Empirical Baseline Audit Tool.
Evaluates actual evaluation datasets against:
1. Analytical chance (1/100)
2. Empirical Uniform Random Predictor
3. Most-Frequent Target Coordinate Predictor
4. Identity / No-Op Predictor (y = x)
5. Mean Displacement Predictor
across splits (alpha=0.33, 0.66, 1.00) and seeds (42, 123, 456).
"""

import os
import sys
from collections import Counter
import numpy as np
import torch
from torch.utils.data import DataLoader

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.data.gridworld import (
    SPLIT_PROGRAMS,
    GridWorldDataset,
    generate_length_ood_programs,
    tensor_to_pos
)
from src.utils.seeding import set_global_seed


def evaluate_baselines_on_split(alpha: float, seed: int, num_samples: int = 600):
    set_global_seed(seed)

    train_progs = SPLIT_PROGRAMS[alpha]['train']
    comp_progs = SPLIT_PROGRAMS[alpha]['comp_ood']
    length_progs = generate_length_ood_programs(num_programs=100, min_len=4, max_len=8, seed=seed + 100)

    id_ds = GridWorldDataset(train_progs, num_samples=num_samples, is_evaluation=True, seed=seed)
    comp_ds = GridWorldDataset(comp_progs, num_samples=num_samples, is_evaluation=True, seed=seed + 2) if comp_progs else None
    len_ds = GridWorldDataset(length_progs, num_samples=num_samples, is_evaluation=True, seed=seed + 3)

    datasets = {'In-Distribution': id_ds, 'Length OOD': len_ds}
    if comp_ds:
        datasets['Compositional OOD'] = comp_ds

    results = {}

    for split_name, ds in datasets.items():
        n = len(ds)
        
        # Collect positions
        xs_pos = [tensor_to_pos(item['xs']) for item in ds.data]
        ys_pos = [tensor_to_pos(item['ys']) for item in ds.data]
        xq_pos = [tensor_to_pos(item['xq']) for item in ds.data]
        yq_pos = [tensor_to_pos(item['yq']) for item in ds.data]

        # 1. Identity / No-op (predict y = x)
        id_self_ex = sum(1 for xs, ys in zip(xs_pos, ys_pos) if xs == ys) / n
        id_transf = sum(1 for xq, yq in zip(xq_pos, yq_pos) if xq == yq) / n

        # 2. Most-Frequent Target Coordinate
        mode_s = Counter(ys_pos).most_common(1)[0][0]
        mode_q = Counter(yq_pos).most_common(1)[0][0]
        mode_self_ex = sum(1 for ys in ys_pos if ys == mode_s) / n
        mode_transf = sum(1 for yq in yq_pos if yq == mode_q) / n

        # 3. Empirical Uniform Random (over 10 trials to smooth noise)
        rand_self_ex_trials = []
        rand_transf_trials = []
        for _ in range(10):
            rand_s = [(np.random.randint(0, 10), np.random.randint(0, 10)) for _ in range(n)]
            rand_q = [(np.random.randint(0, 10), np.random.randint(0, 10)) for _ in range(n)]
            rand_self_ex_trials.append(sum(1 for p, ys in zip(rand_s, ys_pos) if p == ys) / n)
            rand_transf_trials.append(sum(1 for p, yq in zip(rand_q, yq_pos) if p == yq) / n)
        rand_self_ex = float(np.mean(rand_self_ex_trials))
        rand_transf = float(np.mean(rand_transf_trials))

        # 4. Mean displacement predictor
        displacements = [(ys[0] - xs[0], ys[1] - xs[1]) for xs, ys in zip(xs_pos, ys_pos)]
        mean_dr = int(round(np.mean([d[0] for d in displacements])))
        mean_dc = int(round(np.mean([d[1] for d in displacements])))
        disp_preds = [(max(0, min(9, xq[0] + mean_dr)), max(0, min(9, xq[1] + mean_dc))) for xq in xq_pos]
        disp_transf = sum(1 for p, yq in zip(disp_preds, yq_pos) if p == yq) / n

        results[split_name] = {
            'identity_transf': id_transf,
            'identity_self_ex': id_self_ex,
            'most_frequent_target': mode_transf,
            'empirical_uniform_random': rand_transf,
            'mean_displacement_transf': disp_transf,
            'analytical_chance': 0.010
        }

    return results


def main():
    print("=== EMPIRICAL BASELINE AUDIT ACROSS SPLITS AND SEEDS ===\n")
    seeds = [42, 123, 456]
    alphas = [0.33, 0.66, 1.00]

    all_res = {}

    for alpha in alphas:
        print(f"--- alpha = {alpha:.2f} ---")
        all_res[alpha] = {}
        for seed in seeds:
            res = evaluate_baselines_on_split(alpha, seed)
            all_res[alpha][seed] = res

        # Average across seeds
        splits = ['In-Distribution', 'Compositional OOD', 'Length OOD'] if alpha < 1.0 else ['In-Distribution', 'Length OOD']
        for split in splits:
            id_t = [all_res[alpha][s][split]['identity_transf'] for s in seeds]
            mode_t = [all_res[alpha][s][split]['most_frequent_target'] for s in seeds]
            rand_t = [all_res[alpha][s][split]['empirical_uniform_random'] for s in seeds]
            disp_t = [all_res[alpha][s][split]['mean_displacement_transf'] for s in seeds]

            print(f"  Split: {split:18s}")
            print(f"    Analytical Chance:        1.00%")
            print(f"    Empirical Uniform Random: {np.mean(rand_t)*100:.2f}% +/- {np.std(rand_t)*100:.2f}%")
            print(f"    Identity / No-Op (y = x):  {np.mean(id_t)*100:.2f}% +/- {np.std(id_t)*100:.2f}%")
            print(f"    Most-Frequent Target:     {np.mean(mode_t)*100:.2f}% +/- {np.std(mode_t)*100:.2f}%")
            print(f"    Mean Displacement:        {np.mean(disp_t)*100:.2f}% +/- {np.std(disp_t)*100:.2f}%")
        print()

if __name__ == '__main__':
    main()
