"""
Programmatic Audit and Assertion Suite: OTIB-GridWorld Program Space.
Validates the Python implementation in src/data/gridworld.py against
the primary LaTeX source text of Baek et al. (ICML 2026, main_arxiv.tex).
"""

import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from typing import Dict, List, Set
from src.data.gridworld import ANCHORS, SPLIT_PROGRAMS, PRIMITIVES, generate_length_ood_programs

def run_program_space_audit():
    print("=== OTIB-GridWorld Program Space Audit ===")
    
    # 1. Ground Truth from Paper (Appendix C.3 of main_arxiv.tex)
    PAPER_ANCHORS = ['UUU', 'DDD', 'LLL', 'RRR']
    
    PAPER_033_TRAIN = PAPER_ANCHORS + ['U', 'LU', 'DL', 'DR', 'DD', 'DDL', 'DRR']
    PAPER_033_COMP_OOD = ['L', 'R', 'D', 'LL', 'RR', 'UU', 'RU', 'RRL', 'LLU', 'DLL', 'RUU', 'DDR', 'RRU']
    
    # In main_arxiv.tex, DDR appears in both Train and Comp OOD for alpha=0.66
    PAPER_066_TRAIN = PAPER_ANCHORS + ['U', 'D', 'R', 'LU', 'DL', 'DR', 'UU', 'DD', 'RR', 'LUU', 'LLU', 'DRR', 'DDR', 'RRU']
    PAPER_066_COMP_OOD_RAW = ['L', 'LL', 'DLL', 'RU', 'RUU', 'DDR']
    PAPER_066_COMP_OOD_DISJOINT = ['L', 'LL', 'DLL', 'RU', 'RUU']
    
    # For alpha=1.00, paper specifies: "Anchors: UUU, DDD, LLL, RRR. All remaining programs are included."
    # Paper does NOT explicitly enumerate the program strings for alpha=1.00.
    PAPER_100_SPEC = "UNDERSPECIFIED_IN_PAPER_PROSE (All remaining programs included)"
    
    # 2. Implemented Programs in src/data/gridworld.py
    IMPL_ANCHORS = ANCHORS
    IMPL_033_TRAIN = SPLIT_PROGRAMS[0.33]['train']
    IMPL_033_COMP_OOD = SPLIT_PROGRAMS[0.33]['comp_ood']
    
    IMPL_066_TRAIN = SPLIT_PROGRAMS[0.66]['train']
    IMPL_066_COMP_OOD = SPLIT_PROGRAMS[0.66]['comp_ood']
    
    IMPL_100_TRAIN = SPLIT_PROGRAMS[1.00]['train']
    IMPL_100_COMP_OOD = SPLIT_PROGRAMS[1.00]['comp_ood']
    
    # --- AUDIT CHECKS ---
    
    # Check 1: Anchors
    assert set(PAPER_ANCHORS) == set(IMPL_ANCHORS), "Anchor mismatch!"
    print("[PASS] Anchors: Exact match (4 programs: UUU, DDD, LLL, RRR)")
    
    # Check 2: Alpha = 0.33
    missing_033_tr = set(PAPER_033_TRAIN) - set(IMPL_033_TRAIN)
    extra_033_tr = set(IMPL_033_TRAIN) - set(PAPER_033_TRAIN)
    missing_033_ood = set(PAPER_033_COMP_OOD) - set(IMPL_033_COMP_OOD)
    extra_033_ood = set(IMPL_033_COMP_OOD) - set(PAPER_033_COMP_OOD)
    
    assert missing_033_tr == set() and extra_033_tr == set(), f"Alpha 0.33 Train mismatch: missing={missing_033_tr}, extra={extra_033_tr}"
    assert missing_033_ood == set() and extra_033_ood == set(), f"Alpha 0.33 Comp OOD mismatch: missing={missing_033_ood}, extra={extra_033_ood}"
    assert set(IMPL_033_TRAIN).isdisjoint(set(IMPL_033_COMP_OOD)), "Alpha 0.33 Train and Comp OOD are not disjoint!"
    print(f"[PASS] Alpha = 0.33: Exact match! Train ({len(IMPL_033_TRAIN)} progs), Comp OOD ({len(IMPL_033_COMP_OOD)} progs). Strictly disjoint.")
    
    # Check 3: Alpha = 0.66
    missing_066_tr = set(PAPER_066_TRAIN) - set(IMPL_066_TRAIN)
    extra_066_tr = set(IMPL_066_TRAIN) - set(PAPER_066_TRAIN)
    
    assert missing_066_tr == set() and extra_066_tr == set(), f"Alpha 0.66 Train mismatch: missing={missing_066_tr}, extra={extra_066_tr}"
    
    # Check Comp OOD with documented DDR handling
    paper_raw_overlap = set(PAPER_066_TRAIN).intersection(set(PAPER_066_COMP_OOD_RAW))
    print(f"  [NOTE] alpha=0.66 source-list inconsistency: DDR appears in both the training and Comp-OOD lists. We retain DDR in training and exclude it from Comp-OOD to enforce train/test disjointness. Overlap: {paper_raw_overlap}")
    
    diff_066_ood = set(PAPER_066_COMP_OOD_RAW) - set(IMPL_066_COMP_OOD)
    assert diff_066_ood == {'DDR'}, f"Expected only DDR difference in 0.66 Comp OOD, got {diff_066_ood}"
    assert set(IMPL_066_TRAIN).isdisjoint(set(IMPL_066_COMP_OOD)), "Alpha 0.66 Train and Comp OOD must be strictly disjoint!"
    print(f"[PASS] Alpha = 0.66: Train exact match ({len(IMPL_066_TRAIN)} progs). Comp OOD has {len(IMPL_066_COMP_OOD)} disjoint progs (DDR excluded from OOD to enforce disjointness).")
    
    # Check 4: Alpha = 1.00
    print(f"  [NOTE] Alpha = 1.00 in Paper: '{PAPER_100_SPEC}'. Implementation defines {len(IMPL_100_TRAIN)} programs. Marked as Reconstruction Assumption.")
    assert len(IMPL_100_COMP_OOD) == 0, "Alpha 1.00 Comp OOD must be empty!"
    print(f"[PASS] Alpha = 1.00: Comp OOD is empty (exact match to paper). Training pool size = {len(IMPL_100_TRAIN)} (assumption).")
    
    # Check 5: Length OOD
    len_progs = generate_length_ood_programs(100, min_len=4, max_len=8)
    for p in len_progs:
        assert 4 <= len(p) <= 8, f"Length OOD program length {len(p)} outside [4, 8]!"
        assert all(c in PRIMITIVES for c in p), f"Invalid primitive in length program {p}!"
    print(f"[PASS] Length OOD: Generated 100 programs with lengths strictly in [4, 8] over valid primitives (exact match to protocol).")
    
    print("\nALL PROGRAM-SPACE ASSERTIONS COMPLETED SUCCESSFULLY.")

if __name__ == '__main__':
    run_program_space_audit()
