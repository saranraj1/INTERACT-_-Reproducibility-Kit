"""
Dynamic Table Generator for Reproduction Audit.
Reads raw JSON result files directly from reproduction/results/
and prints verified Markdown tables with zero hardcoding.
"""

import os
import sys
import json
import glob
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results')

def load_json(filename):
    path = os.path.join(results_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing result file: {path}")
    with open(path, 'r') as f:
        return json.load(f)

def generate_markdown_tables():
    # Load all relevant result files
    r033_42 = load_json('gridworld_alpha033_seed42.json')
    r066_42 = load_json('gridworld_alpha066_seed42.json')
    r100_42 = load_json('gridworld_alpha100_seed42.json')
    summary_033 = load_json('gridworld_alpha033_multiseed_summary.json')

    print("# REGENERATED TABLES DIRECTLY FROM RAW RESULTS\n")

    # 1. GridWorld alpha = 0.33 (Seed 42)
    print("### GridWorld alpha = 0.33 (Seed 42, 3,000 samples, 35 epochs)")
    print("| Method | In-Dist Self-Ex | In-Dist Transf | Comp OOD Self-Ex | Comp OOD Transf | Length OOD Self-Ex | Length OOD Transf |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in ['Disc-Mono', 'Cont-Mono', 'Cont-Mono-Opt', 'NEO', 'NEO-S']:
        d = r033_42['methods'][m]
        print(f"| **{m}** | {d['id_self_ex']:.3f} | {d['id_transf']:.3f} | {d['comp_self_ex']:.3f} | {d['comp_transf']:.3f} | {d['length_self_ex']:.3f} | {d['length_transf']:.3f} |")
    print(f"*Action Primitiveness:* {r033_42['neo_primitiveness']:.3f}\n")

    # 2. GridWorld alpha = 0.66 (Seed 42)
    print("### GridWorld alpha = 0.66 (Seed 42, 3,000 samples, 35 epochs)")
    print("| Method | In-Dist Self-Ex | In-Dist Transf | Comp OOD Self-Ex | Comp OOD Transf | Length OOD Self-Ex | Length OOD Transf |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in ['Disc-Mono', 'Cont-Mono', 'Cont-Mono-Opt', 'NEO', 'NEO-S']:
        d = r066_42['methods'][m]
        print(f"| **{m}** | {d['id_self_ex']:.3f} | {d['id_transf']:.3f} | {d['comp_self_ex']:.3f} | {d['comp_transf']:.3f} | {d['length_self_ex']:.3f} | {d['length_transf']:.3f} |")
    print(f"*Action Primitiveness:* {r066_42['neo_primitiveness']:.3f}\n")

    # 3. GridWorld alpha = 1.00 (Seed 42)
    print("### GridWorld alpha = 1.00 (Seed 42, 3,000 samples, 35 epochs)")
    print("| Method | In-Dist Self-Ex | In-Dist Transf | Length OOD Self-Ex | Length OOD Transf |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for m in ['Disc-Mono', 'Cont-Mono', 'Cont-Mono-Opt', 'NEO', 'NEO-S']:
        d = r100_42['methods'][m]
        print(f"| **{m}** | {d['id_self_ex']:.3f} | {d['id_transf']:.3f} | {d['length_self_ex']:.3f} | {d['length_transf']:.3f} |")
    print(f"*Action Primitiveness:* {r100_42['neo_primitiveness']:.3f}\n")

    # 4. Multi-seed summary (alpha = 0.33, Seeds 42, 123, 456)
    print("### Multi-Seed Statistical Summary (alpha = 0.33, Seeds 42, 123, 456, 3,000 samples, 35 epochs)")
    print("| Method | In-Dist Self-Ex | In-Dist Transf | Comp OOD Self-Ex | Comp OOD Transf | Length OOD Self-Ex | Length OOD Transf |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in ['Disc-Mono', 'Cont-Mono', 'Cont-Mono-Opt', 'NEO', 'NEO-S']:
        d = summary_033['methods'][m]
        id_se = f"{d['id_self_ex_mean']:.3f} +/- {d['id_self_ex_std']:.3f}"
        id_tr = f"{d['id_transf_mean']:.3f} +/- {d['id_transf_std']:.3f}"
        comp_se = f"{d['comp_self_ex_mean']:.3f} +/- {d['comp_self_ex_std']:.3f}"
        comp_tr = f"{d['comp_transf_mean']:.3f} +/- {d['comp_transf_std']:.3f}"
        len_se = f"{d['length_self_ex_mean']:.3f} +/- {d['length_self_ex_std']:.3f}"
        len_tr = f"{d['length_transf_mean']:.3f} +/- {d['length_transf_std']:.3f}"
        print(f"| **{m}** | ${id_se}$ | ${id_tr}$ | ${comp_se}$ | ${comp_tr}$ | ${len_se}$ | ${len_tr}$ |")
    p_mean = summary_033['primitiveness_mean']
    p_std = summary_033['primitiveness_std']
    print(f"*Multi-Seed Action Primitiveness:* ${p_mean:.3f} \\pm {p_std:.3f}$\n")

if __name__ == '__main__':
    generate_markdown_tables()
