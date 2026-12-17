"""
INTERACT-1A Evaluation Adapter.
Executes frozen model evaluations on the intervention manifest.
Strictly implements:
- Mode 1: One-step teacher-forced evaluation (PRIMARY)
- Mode 2: Open-loop autoregressive rollout (SECONDARY)
Under both Condition T (Original Dynamics) and Condition T' (Intervened Dynamics).
NEO receives NO intervention metadata or altered physics definitions.
"""

from typing import List, Dict, Any, Tuple, Optional
import torch
import numpy as np

from src.models.neo import NeuralTheorizer
from src.models.state_vae import StateVAE
from src.data.gridworld import pos_to_tensor, tensor_to_pos, PRIMITIVE_TO_IDX
from src.evaluation.metrics import compute_code_primitive_alignment


def load_frozen_neo(
    neo_checkpoint_path: str,
    vae_checkpoint_path: Optional[str] = None,
    device: str = "cpu"
) -> NeuralTheorizer:
    """
    Load a strictly frozen NeuralTheorizer checkpoint for evaluation.
    Sets eval() mode and disables all gradient computation.
    """
    state_vae = StateVAE(state_dim=32, beta=1e-5)
    neo = NeuralTheorizer(
        state_vae=state_vae,
        state_dim=32,
        action_dim=16,
        hidden_dim=32,
        ff_dim=128,
        num_primitives=6,
        commitment_cost=0.25,
        lambda_mdl=0.95
    )

    state_dict = torch.load(neo_checkpoint_path, map_location=device, weights_only=True)
    neo.load_state_dict(state_dict)
    if vae_checkpoint_path is not None:
        vae_sd = torch.load(vae_checkpoint_path, map_location=device, weights_only=True)
        neo.state_vae.load_state_dict(vae_sd)
    neo.to(device)
    neo.eval()

    for param in neo.parameters():
        param.requires_grad = False

    return neo


def get_primitive_code_mapping(
    model: NeuralTheorizer,
    device: str = "cpu",
    boundary: str = "clamp"
) -> Dict[str, int]:
    """
    Determine the primary codebook code assigned to each oracle primitive.
    Uses the Code-Primitive Alignment Matrix C:
    c^*(a) = argmax_c C[c, idx(a)]
    """
    alignment = compute_code_primitive_alignment(model, grid_size=10, device=device, boundary=boundary)
    mapping = {}
    for prim_char in ['U', 'R', 'D', 'L']:
        idx = PRIMITIVE_TO_IDX[prim_char]
        best_code = int(np.argmax(alignment[:, idx]))
        mapping[prim_char] = best_code
    return mapping


def evaluate_single_step(
    model: NeuralTheorizer,
    state_rc: Tuple[int, int],
    action_char: str,
    prim_to_code: Dict[str, int],
    device: str = "cpu"
) -> Tuple[int, int]:
    """
    Evaluate one step transition: s_next = decode(executor(encode(s), z_a))
    """
    code_idx = prim_to_code[action_char]
    code_tensor = torch.tensor([code_idx], device=device)
    z = model.codebook.get_embedding(code_tensor)

    x_tensor = pos_to_tensor(state_rc[0], state_rc[1]).unsqueeze(0).to(device)
    s_latent = model.encode(x_tensor)
    s_next = model.executor(s_latent, z)
    y_hat = model.decode(s_next)

    pred_pos = tensor_to_pos(y_hat.squeeze(0))
    return pred_pos


def _rollout_open_loop(
    model: NeuralTheorizer,
    start_state: Tuple[int, int],
    program: str,
    prim_to_code: Dict[str, int],
    device: str = "cpu",
    rollout_mode: str = "latent",
) -> List[Tuple[int, int]]:
    """
    Roll out an open-loop trajectory from `start_state` over `program`.
    `latent` mode propagates `s_{t+1} = executor(s_t, z)` continuously matching `neo.execute_program`;
    `decoded` mode re-encodes decoded discrete coordinates at every step.
    """
    traj = [start_state]
    if rollout_mode == "latent":
        with torch.no_grad():
            curr_latent = model.encode(pos_to_tensor(start_state[0], start_state[1]).unsqueeze(0).to(device))
            for prim in program:
                code_tensor = torch.tensor([prim_to_code[prim]], device=device)
                z = model.codebook.get_embedding(code_tensor)
                curr_latent = model.executor(curr_latent, z)
                y_hat = model.decode(curr_latent)
                traj.append(tensor_to_pos(y_hat.squeeze(0)))
        return traj

    if rollout_mode == "decoded":
        curr_s = start_state
        for prim in program:
            curr_s = evaluate_single_step(model, curr_s, prim, prim_to_code, device=device)
            traj.append(curr_s)
        return traj

    raise ValueError(f"Unknown rollout_mode: {rollout_mode}")


def evaluate_manifest_instance(
    model: NeuralTheorizer,
    instance: Dict[str, Any],
    prim_to_code: Dict[str, int],
    device: str = "cpu",
    rollout_mode: str = "latent",
) -> Dict[str, Any]:
    """
    Evaluate a single manifest instance under both Condition T and Condition T'.
    Produces transition-level records (teacher-forced) and trajectory-level records (open-loop).
    """
    inst_id = instance['instance_id']
    seed = instance['seed']
    category = instance['category']
    program = instance['program']
    prog_len = instance['program_length']
    start_state = tuple(instance['starting_state'])

    orig_traj = [tuple(s) for s in instance['original_trajectory']]
    inter_traj = [tuple(s) for s in instance['intervened_trajectory']]

    affected_indices = set(instance['affected_timestep_indices'])
    first_aff = instance['first_affected_timestep']
    last_aff = instance['last_affected_timestep']
    r_class = instance['R_position_class']

    # -------------------------------------------------------------
    # 1. TEACHER-FORCED EVALUATION (PRIMARY)
    # -------------------------------------------------------------
    tf_records = []

    # Condition T (Control)
    for t in range(prog_len):
        prim = program[t]
        s_t = orig_traj[t]
        true_next = orig_traj[t + 1]
        pred_next = evaluate_single_step(model, s_t, prim, prim_to_code, device=device)
        is_correct = (pred_next == true_next)

        tf_records.append({
            'seed': seed,
            'instance_id': inst_id,
            'category': category,
            'condition': 'T',
            'timestep': t,
            'program': program,
            'primitive': prim,
            'is_affected': (t in affected_indices),
            'true_state': list(s_t),
            'pred_next_state': list(pred_next),
            'true_next_state': list(true_next),
            'correctness': bool(is_correct)
        })

    # Condition T' (Intervention)
    for t in range(prog_len):
        prim = program[t]
        s_prime_t = inter_traj[t]
        true_next_prime = inter_traj[t + 1]
        pred_next_prime = evaluate_single_step(model, s_prime_t, prim, prim_to_code, device=device)
        is_correct = (pred_next_prime == true_next_prime)

        record = {
            'seed': seed,
            'instance_id': inst_id,
            'category': category,
            'condition': 'T_prime',
            'timestep': t,
            'program': program,
            'primitive': prim,
            'is_affected': (t in affected_indices),
            'true_state': list(s_prime_t),
            'pred_next_state': list(pred_next_prime),
            'true_next_state': list(true_next_prime),
            'correctness': bool(is_correct)
        }

        # For affected R transitions: Compute R -> L Alias Diagnostic
        if prim == 'R':
            # 1. Prediction follows original R: clamp(s' + (0, +1))
            orig_r_target = (s_prime_t[0], min(9, s_prime_t[1] + 1))
            # 2. Prediction follows intervened R: clamp(s' + (0, -1)) == true_next_prime
            inter_r_target = (s_prime_t[0], max(0, s_prime_t[1] - 1))
            # 3. Prediction agrees with learned L behavior
            l_behavior_pred = evaluate_single_step(model, s_prime_t, 'L', prim_to_code, device=device)

            record['alias_follows_orig_R'] = bool(pred_next_prime == orig_r_target)
            record['alias_follows_inter_R'] = bool(pred_next_prime == inter_r_target)
            record['alias_agrees_learned_L'] = bool(pred_next_prime == l_behavior_pred)

        tf_records.append(record)

    # -------------------------------------------------------------
    # 2. OPEN-LOOP EVALUATION (SECONDARY)
    # -------------------------------------------------------------
    # Frozen model rollout (Condition T vs Condition T' share identical frozen model dynamics)
    ol_traj_model = _rollout_open_loop(
        model, start_state, program, prim_to_code, device=device, rollout_mode=rollout_mode
    )
    ol_traj_t = ol_traj_model
    ol_traj_t_prime = ol_traj_model

    ol_endpoint_corr_t = (ol_traj_t[-1] == orig_traj[-1])
    ol_exact_traj_corr_t = (ol_traj_t == orig_traj)
    ol_endpoint_corr_t_prime = (ol_traj_t_prime[-1] == inter_traj[-1])
    ol_exact_traj_corr_t_prime = (ol_traj_t_prime == inter_traj)

    # First-Error Analysis on Condition T'
    # t* = min { t in 0..K-1 : pred_next != true_next }
    t_star = None
    for t in range(prog_len):
        if ol_traj_t_prime[t + 1] != inter_traj[t + 1]:
            t_star = t
            break

    failure_regime = "no_error"
    delta_t_star = None
    if t_star is not None:
        if first_aff is None:
            failure_regime = "pre_existing_error"
            delta_t_star = None
        else:
            delta_t_star = t_star - first_aff
            if t_star < first_aff:
                failure_regime = "pre_existing_error"
            elif t_star == first_aff:
                failure_regime = "local_intervention_failure"
            else:
                failure_regime = "delayed_propagation_failure"

    # Open-loop Untouched Accuracy Pre vs Post in Category C
    ol_untouched_pre_correct = 0
    ol_untouched_pre_total = 0
    ol_untouched_post_correct = 0
    ol_untouched_post_total = 0

    if category == 'mixed':
        pre_idx = set(instance.get('unaffected_pre_indices', []))
        post_idx = set(instance.get('unaffected_post_indices', []))
        for t in range(prog_len):
            step_corr = (ol_traj_t_prime[t + 1] == inter_traj[t + 1])
            if t in pre_idx:
                ol_untouched_pre_total += 1
                if step_corr:
                    ol_untouched_pre_correct += 1
            elif t in post_idx:
                ol_untouched_post_total += 1
                if step_corr:
                    ol_untouched_post_correct += 1

    trajectory_record = {
        'seed': seed,
        'instance_id': inst_id,
        'category': category,
        'program': program,
        'program_length': prog_len,
        'R_position_class': r_class,
        'first_affected_timestep': first_aff,
        'last_affected_timestep': last_aff,
        'start_state': list(start_state),
        'ol_traj_T': [list(s) for s in ol_traj_t],
        'orig_traj_T': [list(s) for s in orig_traj],
        'ol_endpoint_corr_T': bool(ol_endpoint_corr_t),
        'ol_exact_traj_corr_T': bool(ol_exact_traj_corr_t),
        'ol_traj_T_prime': [list(s) for s in ol_traj_t_prime],
        'inter_traj_T_prime': [list(s) for s in inter_traj],
        'ol_endpoint_corr_T_prime': bool(ol_endpoint_corr_t_prime),
        'ol_exact_traj_corr_T_prime': bool(ol_exact_traj_corr_t_prime),
        't_star': t_star,
        'delta_t_star': delta_t_star,
        'failure_regime': failure_regime,
        'ol_untouched_pre_correct': ol_untouched_pre_correct,
        'ol_untouched_pre_total': ol_untouched_pre_total,
        'ol_untouched_post_correct': ol_untouched_post_correct,
        'ol_untouched_post_total': ol_untouched_post_total
    }

    return {
        'tf_records': tf_records,
        'trajectory_record': trajectory_record
    }
