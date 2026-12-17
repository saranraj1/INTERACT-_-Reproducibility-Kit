"""
L2T / NEO Forensic Reproduction Audit Diagnostic Script
Authoritative, inference-only forensic investigation.
Meets all requirements of Sections 4, 5, 7, 8, 9, 10, 11, 13, 14, 15 of the Forensic Audit prompt.
"""

import os
import sys
import json
import hashlib
from typing import Dict, List, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repository root is on path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.models.state_vae import StateVAE
from src.models.neo import NeuralTheorizer
from src.models.codebook import VectorQuantizer
from src.models.networks import TheoryProgrammer, ProgramExecutor
from src.training.trainer import NEOTrainer
from src.training.losses import compute_neo_total_loss
from src.data.gridworld import (
    GRID_SIZE, PRIMITIVES, PRIMITIVE_TO_IDX, DELTAS,
    pos_to_tensor, tensor_to_pos, execute_primitive,
    get_primitive_eval_dataset, GridWorldDataset, SPLIT_PROGRAMS
)
from src.evaluation.metrics import (
    compute_action_primitiveness, compute_code_primitive_alignment
)

CHECKPOINTS_DIR = os.path.join(repo_root, "checkpoints")
RESULTS_DIR = os.path.join(repo_root, "results")
OUTPUT_DIR = os.path.join(RESULTS_DIR, "neo_forensic_audit")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEEDS = [42, 123, 456]


def compute_sha256(filepath: str) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count trainable and total parameters of a module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def audit_checkpoints_integrity() -> Dict[str, Any]:
    """Verify hashes and parameter integrity of all frozen checkpoints."""
    manifest_path = os.path.join(CHECKPOINTS_DIR, "checkpoints_manifest.json")
    with open(manifest_path, "r") as f:
        frozen_manifest = json.load(f)

    manifest_map = {item["seed"]: item for item in frozen_manifest}
    results = {}

    for seed in SEEDS:
        vae_path = os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt")
        neo_path = os.path.join(CHECKPOINTS_DIR, f"neo_alpha033_seed{seed}.pt")

        vae_hash = compute_sha256(vae_path)
        neo_hash = compute_sha256(neo_path)

        expected = manifest_map[seed]
        vae_match = (vae_hash == expected["vae_sha256"])
        neo_match = (neo_hash == expected["neo_sha256"])

        # Load checkpoints and verify keys
        vae_ckpt = torch.load(vae_path, map_location="cpu", weights_only=True)
        neo_ckpt = torch.load(neo_path, map_location="cpu", weights_only=True)

        vae_keys = list(vae_ckpt.keys())
        neo_keys = list(neo_ckpt.keys())

        # Instantiate models to check load compatibility
        vae = StateVAE(state_dim=32, beta=1e-5)
        load_vae_res = vae.load_state_dict(vae_ckpt, strict=True)

        neo = NeuralTheorizer(
            state_vae=vae,
            state_dim=32,
            action_dim=16,
            hidden_dim=32,
            ff_dim=128,
            num_primitives=6,
            commitment_cost=0.25,
            lambda_mdl=0.95
        )
        load_neo_res = neo.load_state_dict(neo_ckpt, strict=True)

        results[seed] = {
            "vae_path": vae_path,
            "neo_path": neo_path,
            "vae_sha256": vae_hash,
            "neo_sha256": neo_hash,
            "vae_hash_matches_manifest": vae_match,
            "neo_hash_matches_manifest": neo_match,
            "vae_missing_keys": len(load_vae_res.missing_keys),
            "vae_unexpected_keys": len(load_vae_res.unexpected_keys),
            "neo_missing_keys": len(load_neo_res.missing_keys),
            "neo_unexpected_keys": len(load_neo_res.unexpected_keys),
            "vae_param_counts": {
                "encoder": count_parameters(vae.encoder),
                "decoder": count_parameters(vae.decoder),
                "total": count_parameters(vae)
            },
            "neo_param_counts": {
                "programmer": count_parameters(neo.programmer),
                "executor": count_parameters(neo.executor),
                "codebook": count_parameters(neo.codebook),
                "total_neo_only": count_parameters(neo.programmer)["total"] + count_parameters(neo.executor)["total"] + count_parameters(neo.codebook)["total"],
                "total_with_vae": count_parameters(neo)["total"]
            }
        }

    return results


def audit_vae_reconstruction() -> Dict[str, Any]:
    """Test State VAE reconstruction accuracy and pixel error on canonical states and transitions."""
    results = {}
    canonical_x = [pos_to_tensor(r, c) for r in range(10) for c in range(10)]
    canonical_batch = torch.stack(canonical_x, dim=0)  # (100, 1, 10, 10)
    target_idx = torch.argmax(canonical_batch.view(100, -1), dim=-1)

    prim_dataset = get_primitive_eval_dataset(grid_size=10, boundary='clamp')
    prim_x = torch.stack([item['x'] for item in prim_dataset], dim=0)  # (360, 1, 10, 10)
    prim_y = torch.stack([item['y'] for item in prim_dataset], dim=0)  # (360, 1, 10, 10)
    prim_x_idx = torch.argmax(prim_x.view(len(prim_dataset), -1), dim=-1)
    prim_y_idx = torch.argmax(prim_y.view(len(prim_dataset), -1), dim=-1)

    for seed in SEEDS:
        vae_path = os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt")
        vae = StateVAE(state_dim=32, beta=1e-5)
        vae.load_state_dict(torch.load(vae_path, map_location="cpu", weights_only=True))
        vae.eval()

        with torch.no_grad():
            # 1. Canonical 100 states
            mu_canon = vae.encode(canonical_batch, deterministic=True)
            rec_canon = vae.decode(mu_canon).view(100, -1)
            pred_canon_idx = torch.argmax(rec_canon, dim=-1)
            canon_acc = (pred_canon_idx == target_idx).float().mean().item()
            canon_nll = F.nll_loss(torch.log(rec_canon + 1e-8), target_idx).item()
            canon_l1 = F.l1_loss(rec_canon, canonical_batch.view(100, -1)).item()

            # 2. Primitive transition x states (360 pairs)
            mu_px = vae.encode(prim_x, deterministic=True)
            rec_px = vae.decode(mu_px).view(len(prim_dataset), -1)
            pred_px_idx = torch.argmax(rec_px, dim=-1)
            px_acc = (pred_px_idx == prim_x_idx).float().mean().item()
            px_nll = F.nll_loss(torch.log(rec_px + 1e-8), prim_x_idx).item()

            # 3. Primitive transition y states (360 pairs)
            mu_py = vae.encode(prim_y, deterministic=True)
            rec_py = vae.decode(mu_py).view(len(prim_dataset), -1)
            pred_py_idx = torch.argmax(rec_py, dim=-1)
            py_acc = (pred_py_idx == prim_y_idx).float().mean().item()
            py_nll = F.nll_loss(torch.log(rec_py + 1e-8), prim_y_idx).item()

        results[seed] = {
            "canonical_100_states": {
                "accuracy": canon_acc,
                "nll_nats": canon_nll,
                "l1_error": canon_l1,
                "correct_count": int((pred_canon_idx == target_idx).sum().item())
            },
            "primitive_x_states_360": {
                "accuracy": px_acc,
                "nll_nats": px_nll,
                "correct_count": int((pred_px_idx == prim_x_idx).sum().item())
            },
            "primitive_y_states_360": {
                "accuracy": py_acc,
                "nll_nats": py_nll,
                "correct_count": int((pred_py_idx == prim_y_idx).sum().item())
            }
        }

    return results


def audit_codebook_collapse() -> Dict[str, Any]:
    """Audit codebook vectors, cosine similarities, entropy, and alignment matrix."""
    results = {}
    prim_dataset = get_primitive_eval_dataset(grid_size=10, boundary='clamp')

    for seed in SEEDS:
        vae = StateVAE(state_dim=32, beta=1e-5)
        vae.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo = NeuralTheorizer(state_vae=vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128, num_primitives=6)
        neo.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"neo_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo.eval()

        weights = neo.codebook.embedding.weight.detach()  # (6, 16)
        norms = torch.norm(weights, dim=1).tolist()

        # Pairwise cosine similarity
        normed_weights = F.normalize(weights, p=2, dim=1)
        cos_sim = torch.mm(normed_weights, normed_weights.t()).numpy().tolist()

        # Pairwise L2 distances
        l2_dist = torch.cdist(weights, weights).numpy().tolist()

        # Alignment matrix
        alignment = compute_code_primitive_alignment(neo, grid_size=10, device="cpu", boundary="clamp")
        primitiveness = compute_action_primitiveness(neo, grid_size=10, device="cpu", boundary="clamp")

        # Code usage across alignment matrix
        code_counts = alignment.sum(axis=1).tolist()
        total_assignments = sum(code_counts)
        probs = [c / max(1, total_assignments) for c in code_counts]
        entropy = -sum(p * np.log2(p) for p in probs if p > 0)
        max_possible_entropy = np.log2(6)

        # Action mapping M(a) = argmax_c C[c, a]
        mapped_codes = {PRIMITIVES[a]: int(np.argmax(alignment[:, a])) for a in range(4)}
        mapped_accuracies = {PRIMITIVES[a]: float(alignment[mapped_codes[PRIMITIVES[a]], a]) / 90.0 for a in range(4)}

        results[seed] = {
            "embedding_norms": norms,
            "cosine_similarity_matrix": cos_sim,
            "l2_distance_matrix": l2_dist,
            "alignment_matrix": alignment.tolist(),
            "action_primitiveness": primitiveness,
            "code_assignment_counts": code_counts,
            "code_entropy_bits": float(entropy),
            "max_possible_entropy_bits": float(max_possible_entropy),
            "dead_codes": [i for i, c in enumerate(code_counts) if c == 0],
            "mapped_codes_M_a": mapped_codes,
            "mapped_code_accuracies_on_Dprim": mapped_accuracies
        }

    return results


def audit_transition_levels() -> Dict[str, Any]:
    """
    Decompose transition model into Levels A, B, C, D, E.
    Level A: Oracle one-step (exists any code c that produces y from encoded x?)
    Level B: Per-action optimal code (best single code for that action)
    Level C: Static mapped action code M(a) = argmax_c C[c, a]
    Level D: Inferred theory from support pair on query pair (OTIB Transferability)
    Level E: Full end-to-end NEO spatial accuracy on test sets
    """
    results = {}
    prim_dataset = get_primitive_eval_dataset(grid_size=10, boundary='clamp')

    for seed in SEEDS:
        vae = StateVAE(state_dim=32, beta=1e-5)
        vae.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo = NeuralTheorizer(state_vae=vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128, num_primitives=6)
        neo.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"neo_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo.eval()

        alignment = compute_code_primitive_alignment(neo, grid_size=10, device="cpu", boundary="clamp")
        mapped_codes = {a: int(np.argmax(alignment[:, a])) for a in range(4)}

        level_a_correct = 0
        level_c_correct = 0
        per_action_a = {p: 0 for p in PRIMITIVES}
        per_action_c = {p: 0 for p in PRIMITIVES}
        per_action_total = {p: 0 for p in PRIMITIVES}

        # For Level B: evaluate each code individually for each action
        code_action_matrix = np.zeros((6, 4), dtype=np.int32)

        with torch.no_grad():
            for item in prim_dataset:
                x = item['x'].unsqueeze(0)
                y = item['y'].unsqueeze(0)
                p = item['primitive']
                p_idx = item['prim_idx']
                gt_pos = tensor_to_pos(y.squeeze(0))
                per_action_total[p] += 1

                s_x = neo.encode(x)

                # Level A & B
                any_match = False
                for c_idx in range(6):
                    z = neo.codebook.get_embedding(torch.tensor([c_idx]))
                    s_next = neo.executor(s_x, z)
                    y_hat = neo.decode(s_next)
                    pred_pos = tensor_to_pos(y_hat.squeeze(0))
                    if pred_pos == gt_pos:
                        any_match = True
                        code_action_matrix[c_idx, p_idx] += 1

                if any_match:
                    level_a_correct += 1
                    per_action_a[p] += 1

                # Level C: mapped code M(a)
                c_mapped = mapped_codes[p_idx]
                z_m = neo.codebook.get_embedding(torch.tensor([c_mapped]))
                s_next_m = neo.executor(s_x, z_m)
                y_hat_m = neo.decode(s_next_m)
                pred_pos_m = tensor_to_pos(y_hat_m.squeeze(0))
                if pred_pos_m == gt_pos:
                    level_c_correct += 1
                    per_action_c[p] += 1

        total_prim = len(prim_dataset)
        # Level B: optimal per-action code
        level_b_per_action = {}
        level_b_best_codes = {}
        for a_idx, p in enumerate(PRIMITIVES):
            best_c = int(np.argmax(code_action_matrix[:, a_idx]))
            best_acc = float(code_action_matrix[best_c, a_idx]) / float(per_action_total[p])
            level_b_per_action[p] = best_acc
            level_b_best_codes[p] = best_c
        level_b_overall = float(sum(code_action_matrix[level_b_best_codes[p], a_idx] for a_idx, p in enumerate(PRIMITIVES))) / float(total_prim)

        # Load reproduction results for Level D and E
        res_path = os.path.join(RESULTS_DIR, f"gridworld_alpha033_seed{seed}.json")
        with open(res_path, "r") as f:
            raw_res = json.load(f)

        neo_eval = raw_res["methods"]["NEO"]

        results[seed] = {
            "Level_A_Oracle_Action_Coverage": {
                "overall_accuracy": float(level_a_correct) / float(total_prim),
                "per_action_accuracy": {p: float(per_action_a[p]) / float(per_action_total[p]) for p in PRIMITIVES},
                "interpretation": "Fraction of primitive transitions where at least ONE learned code executed the step correctly"
            },
            "Level_B_Optimal_Code_Per_Action": {
                "overall_accuracy": level_b_overall,
                "per_action_accuracy": level_b_per_action,
                "best_code_per_action": level_b_best_codes,
                "interpretation": "Accuracy if using the empirically best code for each action"
            },
            "Level_C_Mapped_Code_M_a": {
                "overall_accuracy": float(level_c_correct) / float(total_prim),
                "per_action_accuracy": {p: float(per_action_c[p]) / float(per_action_total[p]) for p in PRIMITIVES},
                "interpretation": "Accuracy of static mapped code M(a) used in INTERACT single-step rollouts"
            },
            "Level_D_Theory_Transferability_Query": {
                "in_distribution_transfer": neo_eval["id_transf"],
                "comp_ood_transfer": neo_eval["comp_transf"],
                "length_ood_transfer": neo_eval["length_transf"],
                "interpretation": "Accuracy of executing inferred theory program tau* on new query x_q"
            },
            "Level_E_Self_Explainability_Support": {
                "in_distribution_self_ex": neo_eval["id_self_ex"],
                "comp_ood_self_ex": neo_eval["comp_self_ex"],
                "length_ood_self_ex": neo_eval["length_self_ex"],
                "interpretation": "Accuracy of executing inferred theory program tau* on support demonstration x_s"
            }
        }

    return results


def audit_teacher_forced_vs_open_loop() -> Dict[str, Any]:
    """Evaluate 1-step to 5-step rollouts: teacher forced vs open loop."""
    results = {}
    np.random.seed(42)
    torch.manual_seed(42)

    # Generate 100 evaluation trajectories of length 5
    NUM_TRAJ = 100
    HORIZON = 5
    actions_list = []
    positions_list = []

    for _ in range(NUM_TRAJ):
        # Sample start pos that allows 5 steps
        for attempt in range(500):
            r, c = np.random.randint(0, 10), np.random.randint(0, 10)
            cur_r, cur_c = r, c
            traj_acts = []
            traj_pos = [(cur_r, cur_c)]
            valid = True
            for _ in range(HORIZON):
                a = np.random.choice(PRIMITIVES)
                dr, dc = DELTAS[a]
                nr, nc = cur_r + dr, cur_c + dc
                if 0 <= nr < 10 and 0 <= nc < 10:
                    traj_acts.append(a)
                    traj_pos.append((nr, nc))
                    cur_r, cur_c = nr, nc
                else:
                    valid = False
                    break
            if valid:
                actions_list.append(traj_acts)
                positions_list.append(traj_pos)
                break

    actual_num_traj = len(actions_list)

    for seed in SEEDS:
        vae = StateVAE(state_dim=32, beta=1e-5)
        vae.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo = NeuralTheorizer(state_vae=vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128, num_primitives=6)
        neo.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"neo_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo.eval()

        alignment = compute_code_primitive_alignment(neo, grid_size=10, device="cpu", boundary="clamp")
        mapped_codes = {PRIMITIVE_TO_IDX[p]: int(np.argmax(alignment[:, PRIMITIVE_TO_IDX[p]])) for p in PRIMITIVES}

        # Accumulators for steps 1..5
        tf_spatial_acc = {h: 0 for h in range(1, HORIZON + 1)}
        tf_coord_l1 = {h: 0.0 for h in range(1, HORIZON + 1)}
        ol_spatial_acc = {h: 0 for h in range(1, HORIZON + 1)}
        ol_coord_l1 = {h: 0.0 for h in range(1, HORIZON + 1)}

        with torch.no_grad():
            for i in range(actual_num_traj):
                traj_acts = actions_list[i]
                traj_pos = positions_list[i]

                # Teacher-forced
                for h in range(1, HORIZON + 1):
                    # Step h: input is true state h-1
                    prev_r, prev_c = traj_pos[h - 1]
                    true_next_r, true_next_c = traj_pos[h]
                    act = traj_acts[h - 1]
                    code_idx = mapped_codes[PRIMITIVE_TO_IDX[act]]

                    x_tensor = pos_to_tensor(prev_r, prev_c).unsqueeze(0)
                    s_prev = neo.encode(x_tensor)
                    z = neo.codebook.get_embedding(torch.tensor([code_idx]))
                    s_next = neo.executor(s_prev, z)
                    y_pred = neo.decode(s_next)
                    pred_r, pred_c = tensor_to_pos(y_pred.squeeze(0))

                    if (pred_r, pred_c) == (true_next_r, true_next_c):
                        tf_spatial_acc[h] += 1
                    tf_coord_l1[h] += abs(pred_r - true_next_r) + abs(pred_c - true_next_c)

                # Open-loop
                cur_r, cur_c = traj_pos[0]
                cur_x = pos_to_tensor(cur_r, cur_c).unsqueeze(0)
                cur_s = neo.encode(cur_x)

                for h in range(1, HORIZON + 1):
                    true_next_r, true_next_c = traj_pos[h]
                    act = traj_acts[h - 1]
                    code_idx = mapped_codes[PRIMITIVE_TO_IDX[act]]

                    z = neo.codebook.get_embedding(torch.tensor([code_idx]))
                    next_s = neo.executor(cur_s, z)
                    y_pred = neo.decode(next_s)
                    pred_r, pred_c = tensor_to_pos(y_pred.squeeze(0))

                    if (pred_r, pred_c) == (true_next_r, true_next_c):
                        ol_spatial_acc[h] += 1
                    ol_coord_l1[h] += abs(pred_r - true_next_r) + abs(pred_c - true_next_c)

                    # Feed forward predicted latent for open loop
                    cur_s = next_s

        results[seed] = {
            "num_trajectories": actual_num_traj,
            "teacher_forced": {
                h: {
                    "spatial_accuracy": float(tf_spatial_acc[h]) / float(actual_num_traj),
                    "mean_manhattan_error": float(tf_coord_l1[h]) / float(actual_num_traj)
                }
                for h in range(1, HORIZON + 1)
            },
            "open_loop": {
                h: {
                    "spatial_accuracy": float(ol_spatial_acc[h]) / float(actual_num_traj),
                    "mean_manhattan_error": float(ol_coord_l1[h]) / float(actual_num_traj)
                }
                for h in range(1, HORIZON + 1)
            }
        }

    return results


def trace_ten_hand_examples() -> List[Dict[str, Any]]:
    """Hostile trace of 10 hand-inspectable examples covering all seeds, actions, and positions."""
    examples = []
    test_cases = [
        # (seed, r, c, prim)
        (42, 5, 5, 'U'),
        (42, 5, 5, 'R'),
        (42, 5, 5, 'D'),
        (42, 5, 5, 'L'),
        (123, 2, 3, 'U'),
        (123, 2, 3, 'R'),
        (123, 2, 3, 'D'),
        (456, 7, 8, 'U'),
        (456, 7, 8, 'R'),
        (456, 7, 8, 'D'),
        (456, 7, 8, 'L')
    ]

    for seed, r, c, prim in test_cases:
        vae = StateVAE(state_dim=32, beta=1e-5)
        vae.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo = NeuralTheorizer(state_vae=vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128, num_primitives=6)
        neo.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"neo_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo.eval()

        alignment = compute_code_primitive_alignment(neo, grid_size=10, device="cpu", boundary="clamp")
        p_idx = PRIMITIVE_TO_IDX[prim]
        mapped_code = int(np.argmax(alignment[:, p_idx]))

        dr, dc = DELTAS[prim]
        true_next_r, true_next_c = r + dr, c + dc

        x = pos_to_tensor(r, c).unsqueeze(0)
        y_true = pos_to_tensor(true_next_r, true_next_c).unsqueeze(0)

        with torch.no_grad():
            s_x = neo.encode(x)
            code_tensor = torch.tensor([mapped_code])
            z = neo.codebook.get_embedding(code_tensor)
            s_next = neo.executor(s_x, z)
            y_pred = neo.decode(s_next).squeeze(0).squeeze(0)  # (10, 10)

            flat_prob = y_pred.view(-1)
            pred_idx = int(torch.argmax(flat_prob))
            pred_r, pred_c = pred_idx // 10, pred_idx % 10
            prob_at_pred = float(y_pred[pred_r, pred_c].item())
            prob_at_true = float(y_pred[true_next_r, true_next_c].item())
            prob_at_input = float(y_pred[r, c].item())

            # Also check what ALL 6 codes output from this state
            all_code_preds = []
            for c_i in range(6):
                z_i = neo.codebook.get_embedding(torch.tensor([c_i]))
                s_i = neo.executor(s_x, z_i)
                y_i = neo.decode(s_i).squeeze(0).squeeze(0)
                p_i = int(torch.argmax(y_i.view(-1)))
                all_code_preds.append({
                    "code": c_i,
                    "pred_coord": [p_i // 10, p_i % 10],
                    "prob": float(y_i[p_i // 10, p_i % 10].item())
                })

        examples.append({
            "seed": seed,
            "input_coord": [r, c],
            "true_primitive": prim,
            "expected_next_coord": [true_next_r, true_next_c],
            "mapped_code_M_a": mapped_code,
            "predicted_next_coord": [pred_r, pred_c],
            "is_correct": (pred_r == true_next_r and pred_c == true_next_c),
            "is_stay_in_place": (pred_r == r and pred_c == c),
            "prob_at_predicted": prob_at_pred,
            "prob_at_true": prob_at_true,
            "prob_at_input": prob_at_input,
            "all_codebook_predictions_from_state": all_code_preds,
            "state_latent_norm": float(torch.norm(s_x).item()),
            "next_latent_norm": float(torch.norm(s_next).item())
        })

    return examples


def audit_gradient_flow() -> Dict[str, Any]:
    """Run a fresh forward/backward pass without modifying checkpoints and measure gradient norms."""
    results = {}
    torch.manual_seed(42)

    for seed in SEEDS:
        vae = StateVAE(state_dim=32, beta=1e-5)
        vae.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"state_vae_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))
        neo = NeuralTheorizer(state_vae=vae, state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128, num_primitives=6)
        neo.load_state_dict(torch.load(os.path.join(CHECKPOINTS_DIR, f"neo_alpha033_seed{seed}.pt"), map_location="cpu", weights_only=True))

        # Create trainer to inspect optimizer parameter groups
        trainer = NEOTrainer(model=neo, lr=5e-4, policy_lr_scale=0.25, transition_lr_scale=1.0, device="cpu")
        neo.train()
        trainer.optimizer.zero_grad()

        # Batch of 16 dummy pairs
        batch_x = []
        batch_y = []
        for _ in range(16):
            r, c = np.random.randint(0, 10), np.random.randint(0, 10)
            a = np.random.choice(PRIMITIVES)
            dr, dc = DELTAS[a]
            nr, nc = max(0, min(9, r + dr)), max(0, min(9, c + dc))
            batch_x.append(pos_to_tensor(r, c))
            batch_y.append(pos_to_tensor(nr, nc))
        x_t = torch.stack(batch_x, dim=0)
        y_t = torch.stack(batch_y, dim=0)

        # Forward pass
        forward_res = neo.forward_train(x_t, y_t, K=4, temperature=0.3)
        total_loss, rec_loss, vq_loss, g_loss = compute_neo_total_loss(
            recon_y=forward_res['best_recon'],
            target_y=y_t,
            vq_loss=forward_res['vq_loss'],
            states=forward_res['states'],
            state_vae=neo.state_vae,
            lambda_rec=1.0,
            lambda_vq=1.0,
            lambda_grounding=0.1
        )

        total_loss.backward()

        # Measure gradients by module
        prog_grads = [p.grad for p in neo.programmer.parameters() if p.grad is not None]
        exec_grads = [p.grad for p in neo.executor.parameters() if p.grad is not None]
        code_grads = [p.grad for p in neo.codebook.parameters() if p.grad is not None]
        vae_grads = [p.grad for p in neo.state_vae.parameters() if p.grad is not None]

        prog_norm = torch.sqrt(sum(g.pow(2).sum() for g in prog_grads)).item() if prog_grads else 0.0
        exec_norm = torch.sqrt(sum(g.pow(2).sum() for g in exec_grads)).item() if exec_grads else 0.0
        code_norm = torch.sqrt(sum(g.pow(2).sum() for g in code_grads)).item() if code_grads else 0.0
        vae_norm = torch.sqrt(sum(g.pow(2).sum() for g in vae_grads)).item() if vae_grads else 0.0

        results[seed] = {
            "forward_losses": {
                "total_loss": float(total_loss.item()),
                "rec_loss": float(rec_loss.item()),
                "vq_loss": float(vq_loss.item()),
                "grounding_loss": float(g_loss.item())
            },
            "gradient_norms": {
                "programmer": prog_norm,
                "executor": exec_norm,
                "codebook": code_norm,
                "state_vae": vae_norm
            },
            "ratio_exec_to_prog_norm": (exec_norm / max(1e-8, prog_norm)),
            "num_nonzero_params": {
                "programmer": sum(p.grad.nonzero().size(0) > 0 for p in neo.programmer.parameters() if p.grad is not None),
                "executor": sum(p.grad.nonzero().size(0) > 0 for p in neo.executor.parameters() if p.grad is not None),
                "codebook": sum(p.grad.nonzero().size(0) > 0 for p in neo.codebook.parameters() if p.grad is not None),
                "state_vae": sum(p.grad.nonzero().size(0) > 0 for p in neo.state_vae.parameters() if p.grad is not None)
            },
            "optimizer_learning_rates": {
                "policy_group_0": trainer.optimizer.param_groups[0]['lr'],
                "transition_group_1": trainer.optimizer.param_groups[1]['lr']
            }
        }

    return results


def main():
    print("=" * 70)
    print("STARTING FORENSIC REPRODUCTION AUDIT OF L2T / NEO")
    print("=" * 70)

    print("\n[1/6] Auditing Checkpoint Integrity & Parameter Counts...")
    ckpt_integrity = audit_checkpoints_integrity()

    print("\n[2/6] Auditing State VAE Reconstruction Separately...")
    vae_audit = audit_vae_reconstruction()

    print("\n[3/6] Auditing Action Codebook Collapse & Entropies...")
    codebook_audit = audit_codebook_collapse()

    print("\n[4/6] Decomposing Transition Model (Levels A, B, C, D, E)...")
    transition_levels = audit_transition_levels()

    print("\n[5/6] Evaluating Teacher-Forced vs Open-Loop (1..5 Steps)...")
    tf_vs_ol = audit_teacher_forced_vs_open_loop()

    print("\n[6/6] Tracing 10 Hand-Inspectable Examples & Gradient Flow...")
    hand_examples = trace_ten_hand_examples()
    gradient_audit = audit_gradient_flow()

    manifest = {
        "checkpoint_integrity": ckpt_integrity,
        "vae_reconstruction": vae_audit,
        "codebook_collapse": codebook_audit,
        "transition_model_decomposition": transition_levels,
        "teacher_forced_vs_open_loop": tf_vs_ol,
        "ten_hand_inspectable_examples": hand_examples,
        "gradient_flow_audit": gradient_audit
    }

    out_manifest_path = os.path.join(OUTPUT_DIR, "neo_forensic_manifest.json")
    with open(out_manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nAudit complete! Manifest successfully saved to:\n  {out_manifest_path}")


if __name__ == "__main__":
    main()
