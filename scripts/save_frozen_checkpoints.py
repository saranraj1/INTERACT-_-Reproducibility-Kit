"""
Deterministic Frozen Checkpoint Generator for L2T / NEO.
Saves exact model weights for Seeds 42, 123, 456 into reproduction/checkpoints/
without modifying any reproduction result JSONs.
Verifies fidelity against existing reproduction results.
"""

import os
import sys
import json
import hashlib
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.data.gridworld import (
    SPLIT_PROGRAMS,
    GridWorldDataset,
    generate_length_ood_programs
)
from src.models.state_vae import StateVAE
from src.models.neo import NeuralTheorizer
from src.training.trainer import pretrain_state_vae, NEOTrainer
from src.evaluation.evaluator import evaluate_model_on_dataset
from src.evaluation.metrics import compute_action_primitiveness, compute_code_primitive_alignment
from src.utils.seeding import set_global_seed


def set_seed(seed: int):
    set_global_seed(seed)


def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def generate_and_save_checkpoint(seed: int, config_path: str, checkpoint_dir: str):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    set_seed(seed)
    alpha = float(cfg['alpha'])
    device = "cpu"
    boundary = 'clamp'
    n_train = 3000
    n_eval = 600
    epochs = 35

    print(f"\n=======================================================")
    print(f"Generating Frozen Checkpoint: Seed {seed} | alpha={alpha}")
    print(f"=======================================================")

    train_progs = SPLIT_PROGRAMS[alpha]['train']
    comp_progs = SPLIT_PROGRAMS[alpha]['comp_ood']
    length_progs = generate_length_ood_programs(num_programs=100, min_len=4, max_len=8, seed=seed + 100)

    train_ds = GridWorldDataset(train_progs, num_samples=n_train, is_evaluation=False, boundary=boundary, seed=seed)
    id_test_ds = GridWorldDataset(train_progs, num_samples=n_eval, is_evaluation=True, boundary=boundary, seed=seed + 1)
    comp_test_ds = GridWorldDataset(comp_progs, num_samples=n_eval, is_evaluation=True, boundary=boundary, seed=seed + 2) if comp_progs else None
    len_test_ds = GridWorldDataset(length_progs, num_samples=n_eval, is_evaluation=True, boundary=boundary, seed=seed + 3)

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.get('batch_size', 128), shuffle=True, generator=dl_gen)
    id_loader = DataLoader(id_test_ds, batch_size=64)
    comp_loader = DataLoader(comp_test_ds, batch_size=64) if comp_test_ds else None
    len_loader = DataLoader(len_test_ds, batch_size=64)

    # 1. State VAE
    state_vae = StateVAE(state_dim=cfg.get('state_dim', 32), beta=1e-5)
    pretrain_state_vae(state_vae, train_loader, num_epochs=50, lr=5e-3, device=device)

    # 2. NEO
    neo = NeuralTheorizer(
        state_vae=state_vae,
        state_dim=cfg.get('state_dim', 32),
        action_dim=cfg.get('action_dim', 16),
        hidden_dim=cfg.get('hidden_dim', 32),
        ff_dim=cfg.get('ff_dim', 128),
        num_primitives=cfg.get('codebook_size', 6),
        commitment_cost=cfg.get('commitment_cost', 0.25),
        lambda_mdl=cfg.get('lambda_mdl', 0.95)
    )

    neo_trainer = NEOTrainer(
        model=neo,
        lr=cfg.get('learning_rate', 5e-4),
        policy_lr_scale=cfg.get('policy_lr_scale', 0.25),
        transition_lr_scale=cfg.get('transition_lr_scale', 1.0),
        weight_decay=cfg.get('weight_decay', 1e-2),
        tau_start=cfg.get('gumbel_tau_start', 0.3),
        tau_end=cfg.get('gumbel_tau_end', 0.1),
        lambda_rec=cfg.get('lambda_rec', 1.0),
        lambda_vq=cfg.get('lambda_vq', 1.0),
        lambda_grounding=cfg.get('lambda_grounding', 0.1),
        device=device
    )

    for ep in range(epochs):
        neo_trainer.train_epoch(train_loader, epoch=ep, total_epochs=epochs, K=cfg.get('k_train', 4))

    # Save checkpoints
    os.makedirs(checkpoint_dir, exist_ok=True)
    vae_path = os.path.join(checkpoint_dir, f"state_vae_alpha033_seed{seed}.pt")
    neo_path = os.path.join(checkpoint_dir, f"neo_alpha033_seed{seed}.pt")

    torch.save(state_vae.state_dict(), vae_path)
    torch.save(neo.state_dict(), neo_path)

    vae_hash = compute_sha256(vae_path)
    neo_hash = compute_sha256(neo_path)

    print(f"Saved State VAE: {vae_path} (SHA256: {vae_hash[:16]}...)")
    print(f"Saved NEO: {neo_path} (SHA256: {neo_hash[:16]}...)")

    # Evaluate for fidelity check against reproduction results
    id_eval = evaluate_model_on_dataset(neo, id_loader, K=4, device=device, use_tts=False)
    comp_eval = evaluate_model_on_dataset(neo, comp_loader, K=4, device=device, use_tts=False) if comp_loader else None
    len_eval = evaluate_model_on_dataset(neo, len_loader, K=10, device=device, use_tts=False)
    primitiveness = compute_action_primitiveness(neo, grid_size=10, device=device, boundary=boundary)
    alignment = compute_code_primitive_alignment(neo, grid_size=10, device=device, boundary=boundary)

    # Load existing reproduction JSON to verify match
    reprod_json_path = os.path.join(repo_root, 'results', f"gridworld_alpha033_seed{seed}.json")
    if os.path.exists(reprod_json_path):
        with open(reprod_json_path, 'r') as f:
            saved_data = json.load(f)
        saved_neo = saved_data['methods']['NEO']
        print("\n--- Reproduction Fidelity Verification ---")
        print(f"ID Transf:         Computed={id_eval['transferability']:.4f} | Saved={saved_neo['id_transf']:.4f}")
        if comp_eval:
            print(f"Comp Transf:       Computed={comp_eval['transferability']:.4f} | Saved={saved_neo['comp_transf']:.4f}")
        print(f"Length Transf:     Computed={len_eval['transferability']:.4f} | Saved={saved_neo['length_transf']:.4f}")
        print(f"Primitiveness:     Computed={primitiveness:.4f} | Saved={saved_data.get('neo_primitiveness', 0):.4f}")
    
    return {
        'seed': seed,
        'vae_path': vae_path,
        'neo_path': neo_path,
        'vae_sha256': vae_hash,
        'neo_sha256': neo_hash,
        'id_transf': id_eval['transferability'],
        'comp_transf': comp_eval['transferability'] if comp_eval else None,
        'len_transf': len_eval['transferability'],
        'primitiveness': primitiveness,
        'alignment_matrix': alignment.tolist()
    }


def main():
    config_path = os.path.join(repo_root, 'configs', 'gridworld_alpha033.yaml')
    checkpoint_dir = os.path.join(repo_root, 'checkpoints')
    manifest_meta = []

    for s in [42, 123, 456]:
        meta = generate_and_save_checkpoint(s, config_path, checkpoint_dir)
        manifest_meta.append(meta)

    meta_file = os.path.join(checkpoint_dir, 'checkpoints_manifest.json')
    with open(meta_file, 'w') as f:
        json.dump(manifest_meta, f, indent=2)
    print(f"\nAll checkpoints generated and saved. Metadata recorded at {meta_file}")


if __name__ == '__main__':
    main()
