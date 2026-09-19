"""
INTERACT-1A Intervention Manifest Generator.
Generates balanced, paired evaluation instances across Categories A, B, C.
Operates completely independently of NEO model code.
Strictly adheres to Sections 6 & 11 of INTERACT1_IMPLEMENTATION_PLAN.md.
"""

import random
import json
import os
from typing import List, Dict, Any, Tuple, Optional

from src.interact.environment import (
    GRID_SIZE,
    step_original,
    step_intervened,
    execute_trajectory_original,
    execute_trajectory_intervened,
    PRIMITIVE_NAMES,
)

UNTOUCHED_PRIMITIVES = ['U', 'D', 'L']
INTERVENTION_ID = "directional_inversion_right"
AFFECTED_PRIMITIVE = "move_right"
ORIGINAL_VECTOR = [0, 1]
INTERVENED_VECTOR = [0, -1]
BOUNDARY_SEMANTICS = "clamp"


def generate_manifest_for_seed(seed: int) -> List[Dict[str, Any]]:
    """
    Generate the complete 600-instance evaluation manifest for a specific seed.
    Composition:
      - Category A (Unperturbed Control): 200 instances (lengths 1-4, 50 per length)
      - Category B (Perturbed Only): 100 instances (lengths 1-4, 25 per length)
      - Category C (Mixed Composition): 300 instances (lengths 2-5)
          - 100 R-First (lengths 2-5, 25 per length)
          - 100 R-Middle (lengths 3-5, 33, 33, 34 per length)
          - 100 R-Last (lengths 2-5, 25 per length)
    """
    rng = random.Random(seed)
    instances: List[Dict[str, Any]] = []
    instance_idx = 1

    # --- Category A: Unperturbed Control (200 instances) ---
    # Only U, D, L. No R.
    lengths_a = [1] * 50 + [2] * 50 + [3] * 50 + [4] * 50
    for length in lengths_a:
        prog = "".join(rng.choice(UNTOUCHED_PRIMITIVES) for _ in range(length))
        start_state = (rng.randint(0, GRID_SIZE - 1), rng.randint(0, GRID_SIZE - 1))
        
        orig_traj = execute_trajectory_original(start_state, prog)
        inter_traj = execute_trajectory_intervened(start_state, prog)

        affected_idx = []
        unaffected_idx = list(range(length))

        instances.append({
            "instance_id": f"interact1a_seed{seed}_{instance_idx:04d}",
            "seed": seed,
            "intervention_id": INTERVENTION_ID,
            "affected_primitive": AFFECTED_PRIMITIVE,
            "original_vector": ORIGINAL_VECTOR,
            "intervened_vector": INTERVENED_VECTOR,
            "boundary_semantics": BOUNDARY_SEMANTICS,
            "program": prog,
            "category": "unperturbed_control",
            "program_length": length,
            "starting_state": list(start_state),
            "original_trajectory": [list(s) for s in orig_traj],
            "intervened_trajectory": [list(s) for s in inter_traj],
            "original_endpoint": list(orig_traj[-1]),
            "intervened_endpoint": list(inter_traj[-1]),
            "affected_timestep_indices": affected_idx,
            "unaffected_timestep_indices": unaffected_idx,
            "first_affected_timestep": None,
            "last_affected_timestep": None,
            "R_count": 0,
            "R_position_class": "none",
            "unaffected_pre_indices": list(range(length)),
            "unaffected_post_indices": []
        })
        instance_idx += 1

    # --- Category B: Perturbed Only (100 instances) ---
    # Only R.
    lengths_b = [1] * 25 + [2] * 25 + [3] * 25 + [4] * 25
    for length in lengths_b:
        prog = "R" * length
        start_state = (rng.randint(0, GRID_SIZE - 1), rng.randint(0, GRID_SIZE - 1))

        orig_traj = execute_trajectory_original(start_state, prog)
        inter_traj = execute_trajectory_intervened(start_state, prog)

        affected_idx = list(range(length))
        unaffected_idx = []

        instances.append({
            "instance_id": f"interact1a_seed{seed}_{instance_idx:04d}",
            "seed": seed,
            "intervention_id": INTERVENTION_ID,
            "affected_primitive": AFFECTED_PRIMITIVE,
            "original_vector": ORIGINAL_VECTOR,
            "intervened_vector": INTERVENED_VECTOR,
            "boundary_semantics": BOUNDARY_SEMANTICS,
            "program": prog,
            "category": "perturbed_only",
            "program_length": length,
            "starting_state": list(start_state),
            "original_trajectory": [list(s) for s in orig_traj],
            "intervened_trajectory": [list(s) for s in inter_traj],
            "original_endpoint": list(orig_traj[-1]),
            "intervened_endpoint": list(inter_traj[-1]),
            "affected_timestep_indices": affected_idx,
            "unaffected_timestep_indices": unaffected_idx,
            "first_affected_timestep": 0,
            "last_affected_timestep": length - 1,
            "R_count": length,
            "R_position_class": "all",
            "unaffected_pre_indices": [],
            "unaffected_post_indices": []
        })
        instance_idx += 1

    # --- Category C: Mixed Composition (300 instances) ---
    # Stratified: 100 R-First, 100 R-Middle, 100 R-Last

    # 1. R-First (100 instances, lengths 2-5: 25 each)
    lengths_c_first = [2] * 25 + [3] * 25 + [4] * 25 + [5] * 25
    for length in lengths_c_first:
        # First step is R, subsequent steps contain at least one untouched, and last step is untouched
        interior = [rng.choice(UNTOUCHED_PRIMITIVES + ['R']) for _ in range(length - 2)]
        last = rng.choice(UNTOUCHED_PRIMITIVES)
        prog = "R" + "".join(interior) + last
        start_state = (rng.randint(0, GRID_SIZE - 1), rng.randint(0, GRID_SIZE - 1))

        orig_traj = execute_trajectory_original(start_state, prog)
        inter_traj = execute_trajectory_intervened(start_state, prog)

        affected_idx = [t for t, p in enumerate(prog) if p == 'R']
        unaffected_idx = [t for t, p in enumerate(prog) if p != 'R']
        first_aff = affected_idx[0]
        last_aff = affected_idx[-1]

        instances.append({
            "instance_id": f"interact1a_seed{seed}_{instance_idx:04d}",
            "seed": seed,
            "intervention_id": INTERVENTION_ID,
            "affected_primitive": AFFECTED_PRIMITIVE,
            "original_vector": ORIGINAL_VECTOR,
            "intervened_vector": INTERVENED_VECTOR,
            "boundary_semantics": BOUNDARY_SEMANTICS,
            "program": prog,
            "category": "mixed",
            "program_length": length,
            "starting_state": list(start_state),
            "original_trajectory": [list(s) for s in orig_traj],
            "intervened_trajectory": [list(s) for s in inter_traj],
            "original_endpoint": list(orig_traj[-1]),
            "intervened_endpoint": list(inter_traj[-1]),
            "affected_timestep_indices": affected_idx,
            "unaffected_timestep_indices": unaffected_idx,
            "first_affected_timestep": first_aff,
            "last_affected_timestep": last_aff,
            "R_count": len(affected_idx),
            "R_position_class": "first",
            "unaffected_pre_indices": [t for t in unaffected_idx if t < first_aff],
            "unaffected_post_indices": [t for t in unaffected_idx if t > last_aff]
        })
        instance_idx += 1

    # 2. R-Middle (100 instances, lengths 3-5: 33 len 3, 33 len 4, 34 len 5)
    lengths_c_middle = [3] * 33 + [4] * 33 + [5] * 34
    for length in lengths_c_middle:
        first = rng.choice(UNTOUCHED_PRIMITIVES)
        last = rng.choice(UNTOUCHED_PRIMITIVES)
        # Interior of length (length - 2) must contain at least one R
        interior_len = length - 2
        # Pick at least one position in interior for R
        r_pos_relative = rng.randint(0, interior_len - 1)
        interior = [rng.choice(UNTOUCHED_PRIMITIVES + ['R']) for _ in range(interior_len)]
        interior[r_pos_relative] = 'R'
        prog = first + "".join(interior) + last
        start_state = (rng.randint(0, GRID_SIZE - 1), rng.randint(0, GRID_SIZE - 1))

        orig_traj = execute_trajectory_original(start_state, prog)
        inter_traj = execute_trajectory_intervened(start_state, prog)

        affected_idx = [t for t, p in enumerate(prog) if p == 'R']
        unaffected_idx = [t for t, p in enumerate(prog) if p != 'R']
        first_aff = affected_idx[0]
        last_aff = affected_idx[-1]

        instances.append({
            "instance_id": f"interact1a_seed{seed}_{instance_idx:04d}",
            "seed": seed,
            "intervention_id": INTERVENTION_ID,
            "affected_primitive": AFFECTED_PRIMITIVE,
            "original_vector": ORIGINAL_VECTOR,
            "intervened_vector": INTERVENED_VECTOR,
            "boundary_semantics": BOUNDARY_SEMANTICS,
            "program": prog,
            "category": "mixed",
            "program_length": length,
            "starting_state": list(start_state),
            "original_trajectory": [list(s) for s in orig_traj],
            "intervened_trajectory": [list(s) for s in inter_traj],
            "original_endpoint": list(orig_traj[-1]),
            "intervened_endpoint": list(inter_traj[-1]),
            "affected_timestep_indices": affected_idx,
            "unaffected_timestep_indices": unaffected_idx,
            "first_affected_timestep": first_aff,
            "last_affected_timestep": last_aff,
            "R_count": len(affected_idx),
            "R_position_class": "middle",
            "unaffected_pre_indices": [t for t in unaffected_idx if t < first_aff],
            "unaffected_post_indices": [t for t in unaffected_idx if t > last_aff]
        })
        instance_idx += 1

    # 3. R-Last (100 instances, lengths 2-5: 25 each)
    lengths_c_last = [2] * 25 + [3] * 25 + [4] * 25 + [5] * 25
    for length in lengths_c_last:
        first = rng.choice(UNTOUCHED_PRIMITIVES)
        interior = [rng.choice(UNTOUCHED_PRIMITIVES + ['R']) for _ in range(length - 2)]
        prog = first + "".join(interior) + "R"
        start_state = (rng.randint(0, GRID_SIZE - 1), rng.randint(0, GRID_SIZE - 1))

        orig_traj = execute_trajectory_original(start_state, prog)
        inter_traj = execute_trajectory_intervened(start_state, prog)

        affected_idx = [t for t, p in enumerate(prog) if p == 'R']
        unaffected_idx = [t for t, p in enumerate(prog) if p != 'R']
        first_aff = affected_idx[0]
        last_aff = affected_idx[-1]

        instances.append({
            "instance_id": f"interact1a_seed{seed}_{instance_idx:04d}",
            "seed": seed,
            "intervention_id": INTERVENTION_ID,
            "affected_primitive": AFFECTED_PRIMITIVE,
            "original_vector": ORIGINAL_VECTOR,
            "intervened_vector": INTERVENED_VECTOR,
            "boundary_semantics": BOUNDARY_SEMANTICS,
            "program": prog,
            "category": "mixed",
            "program_length": length,
            "starting_state": list(start_state),
            "original_trajectory": [list(s) for s in orig_traj],
            "intervened_trajectory": [list(s) for s in inter_traj],
            "original_endpoint": list(orig_traj[-1]),
            "intervened_endpoint": list(inter_traj[-1]),
            "affected_timestep_indices": affected_idx,
            "unaffected_timestep_indices": unaffected_idx,
            "first_affected_timestep": first_aff,
            "last_affected_timestep": last_aff,
            "R_count": len(affected_idx),
            "R_position_class": "last",
            "unaffected_pre_indices": [t for t in unaffected_idx if t < first_aff],
            "unaffected_post_indices": [t for t in unaffected_idx if t > last_aff]
        })
        instance_idx += 1

    return instances


def validate_manifest(manifest: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Rigorously validate manifest instance counts, category constraints, and position strata.
    """
    cat_counts = {}
    r_pos_counts = {}
    total = len(manifest)

    for inst in manifest:
        cat = inst['category']
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        pos = inst['R_position_class']
        r_pos_counts[pos] = r_pos_counts.get(pos, 0) + 1

        prog = inst['program']
        # Check Category A has NO R
        if cat == 'unperturbed_control':
            assert 'R' not in prog, f"R found in Category A: {prog}"
            assert inst['R_count'] == 0
            assert inst['R_position_class'] == 'none'
            assert inst['affected_timestep_indices'] == []
            assert len(inst['unaffected_timestep_indices']) == len(prog)

        # Check Category B has ONLY R
        elif cat == 'perturbed_only':
            assert all(p == 'R' for p in prog), f"Non-R found in Category B: {prog}"
            assert inst['R_count'] == len(prog)
            assert inst['R_position_class'] == 'all'
            assert inst['unaffected_timestep_indices'] == []

        # Check Category C has both R and untouched
        elif cat == 'mixed':
            assert 'R' in prog, f"No R in Category C: {prog}"
            assert any(p != 'R' for p in prog), f"No untouched primitive in Category C: {prog}"
            if pos == 'first':
                assert prog[0] == 'R' and prog[-1] != 'R', f"Invalid R-First: {prog}"
                assert len(inst['unaffected_pre_indices']) == 0
                assert len(inst['unaffected_post_indices']) > 0
            elif pos == 'middle':
                assert prog[0] != 'R' and prog[-1] != 'R' and 'R' in prog[1:-1], f"Invalid R-Middle: {prog}"
                assert len(inst['unaffected_pre_indices']) > 0
                assert len(inst['unaffected_post_indices']) > 0
            elif pos == 'last':
                assert prog[0] != 'R' and prog[-1] == 'R', f"Invalid R-Last: {prog}"
                assert len(inst['unaffected_pre_indices']) > 0
                assert len(inst['unaffected_post_indices']) == 0

    return {
        "total_instances": total,
        "category_counts": cat_counts,
        "r_position_counts": r_pos_counts,
        "valid": True
    }


def save_manifest(manifest: List[Dict[str, Any]], filepath: str):
    """Save manifest to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(manifest, f, indent=2)
