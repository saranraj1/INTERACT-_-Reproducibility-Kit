"""
Generate Multi-Seed Summary for Boundary Semantics Ablation.
Aggregates seeds 42, 123, 456 for boundary='wrap' and compares against boundary='clamp'.
"""

import os
import sys
import json
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.utils.paths import resolve_reproduction_root


def summarize_wrap_ablation():
    results_dir = str(resolve_reproduction_root() / "results")
    seeds = [42, 123, 456]
    
    wrap_files = [os.path.join(results_dir, f"ablation_wrap_gridworld_alpha033_seed{s}.json") for s in seeds]
    existing_wrap_files = [f for f in wrap_files if os.path.exists(f)]
    
    if len(existing_wrap_files) < len(seeds):
        print(f"Waiting for all seeds. Found {len(existing_wrap_files)} of {len(seeds)}.")
        return None
        
    runs = []
    for f in wrap_files:
        with open(f, 'r') as fp:
            runs.append(json.load(fp))
            
    methods = list(runs[0]['methods'].keys())
    metrics = ['id_self_ex', 'id_transf', 'comp_self_ex', 'comp_transf', 'length_self_ex', 'length_transf']
    
    summary = {
        'alpha': 0.33,
        'boundary': 'wrap',
        'seeds': seeds,
        'std_ddof': 1,
        'primitiveness_mean': float(np.mean([r['neo_primitiveness'] for r in runs])),
        'primitiveness_std': float(np.std([r['neo_primitiveness'] for r in runs], ddof=1)),
        'methods': {}
    }
    
    for m in methods:
        summary['methods'][m] = {}
        for met in metrics:
            vals = [r['methods'][m][met] for r in runs if r['methods'][m][met] is not None]
            if vals:
                summary['methods'][m][f"{met}_mean"] = float(np.mean(vals))
                summary['methods'][m][f"{met}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            else:
                summary['methods'][m][f"{met}_mean"] = None
                summary['methods'][m][f"{met}_std"] = None
                
    out_path = os.path.join(results_dir, "ablation_wrap_gridworld_alpha033_multiseed_summary.json")
    with open(out_path, 'w') as fp:
        json.dump(summary, fp, indent=2)
    print(f"Saved wrap summary to {out_path}")
    return summary

if __name__ == '__main__':
    summarize_wrap_ablation()
