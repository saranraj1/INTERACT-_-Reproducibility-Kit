"""
Main GridWorld Benchmark Experiment Runner.
Executes complete evaluation across:
- Methods: NEO, NEO-S (select@B), Disc-Mono, Cont-Mono, Cont-Mono-Opt
- Splits: In-Distribution, Compositional OOD, Length OOD
- Metrics: Self-Explainability, Transferability, Action Primitiveness, Alignment Matrix
"""

import sys
import os
import argparse
import time
import json
import yaml
import numpy as np
import torch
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
from src.models.baselines import DiscreteMonolithic, ContinuousMonolithic
from src.training.trainer import pretrain_state_vae, NEOTrainer
from src.evaluation.evaluator import evaluate_model_on_dataset, evaluate_baseline_on_dataset
from src.evaluation.metrics import compute_action_primitiveness, compute_code_primitive_alignment


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_discrete_monolithic(
    model: DiscreteMonolithic,
    dataloader: DataLoader,
    num_epochs: int = 50,
    lr: float = 5e-3,
    device: str = "cpu"
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    model.state_vae.eval()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in dataloader:
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            optimizer.zero_grad()
            out = model.forward_train(x, y)
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += out['loss'].item()


def train_continuous_monolithic(
    model: ContinuousMonolithic,
    dataloader: DataLoader,
    num_epochs: int = 50,
    lr: float = 5e-3,
    device: str = "cpu"
):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()
    model.state_vae.eval()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in dataloader:
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            optimizer.zero_grad()
            out = model.forward_train(x, y)
            out['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += out['loss'].item()


def run_experiment(config_path: str, override_epochs: int = None, override_samples: int = None, seed_override: int = None, boundary: str = 'clamp'):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    seed = seed_override if seed_override is not None else cfg.get('seed', 42)
    set_seed(seed)

    alpha = float(cfg['alpha'])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Starting GridWorld Experiment: alpha={alpha} | Seed={seed} | Boundary={boundary} | Device={device} ===")

    # 1. Dataset generation
    train_progs = SPLIT_PROGRAMS[alpha]['train']
    comp_progs = SPLIT_PROGRAMS[alpha]['comp_ood']
    length_progs = generate_length_ood_programs(num_programs=100, min_len=4, max_len=8)

    n_train = override_samples if override_samples is not None else cfg.get('num_train', 10000)
    n_id = min(1000, n_train // 5)
    n_comp = min(1000, n_train // 5) if comp_progs else 0
    n_len = min(1000, n_train // 5)

    # Record actual runtime parameters into cfg to ensure provenance integrity
    cfg['actual_num_train'] = n_train
    cfg['actual_num_id_test'] = n_id
    cfg['actual_num_comp_test'] = n_comp
    cfg['actual_num_length_test'] = n_len
    cfg['actual_seed'] = seed
    cfg['actual_boundary'] = boundary

    train_ds = GridWorldDataset(train_progs, num_samples=n_train, is_evaluation=False, boundary=boundary)
    id_test_ds = GridWorldDataset(train_progs, num_samples=n_id, is_evaluation=True, boundary=boundary)
    comp_test_ds = GridWorldDataset(comp_progs, num_samples=n_comp, is_evaluation=True, boundary=boundary) if comp_progs else None
    len_test_ds = GridWorldDataset(length_progs, num_samples=n_len, is_evaluation=True, boundary=boundary)

    batch_size = cfg.get('batch_size', 128)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    id_loader = DataLoader(id_test_ds, batch_size=64)
    comp_loader = DataLoader(comp_test_ds, batch_size=64) if comp_test_ds else None
    len_loader = DataLoader(len_test_ds, batch_size=64)

    # 2. State VAE pretraining
    state_vae = StateVAE(state_dim=cfg.get('state_dim', 32), beta=1e-5)
    vae_epochs = 50
    pretrain_state_vae(state_vae, train_loader, num_epochs=vae_epochs, lr=5e-3, device=device)

    # 3. Model Initializations
    epochs = override_epochs if override_epochs is not None else cfg.get('max_epochs', 50)
    cfg['actual_epochs'] = epochs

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

    disc_mono = DiscreteMonolithic(
        state_vae=state_vae,
        state_dim=cfg.get('state_dim', 32),
        action_dim=cfg.get('action_dim', 16),
        hidden_dim=cfg.get('hidden_dim', 32),
        ff_dim=cfg.get('ff_dim', 128),
        codebook_size=36
    )

    cont_mono = ContinuousMonolithic(
        state_vae=state_vae,
        state_dim=cfg.get('state_dim', 32),
        action_dim=cfg.get('action_dim', 16),
        hidden_dim=cfg.get('hidden_dim', 32),
        ff_dim=cfg.get('ff_dim', 128),
        beta=0.01
    )

    # 4. Training NEO
    print(f"\n--- Training NEO for {epochs} epochs ---")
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

    t0 = time.time()
    for ep in range(epochs):
        ep_metrics = neo_trainer.train_epoch(train_loader, epoch=ep, total_epochs=epochs, K=cfg.get('k_train', 4))
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"  NEO Epoch {ep+1:02d}/{epochs:02d} | Loss: {ep_metrics['loss']:.5f} | NLL: {ep_metrics['rec_loss']:.5f} | VQ: {ep_metrics['vq_loss']:.5f} | Grounding: {ep_metrics['grounding_loss']:.5f}", flush=True)
    neo_train_time = time.time() - t0

    # 5. Training Baselines
    print(f"\n--- Training Discrete Monolithic (Disc-Mono) ---", flush=True)
    train_discrete_monolithic(disc_mono, train_loader, num_epochs=epochs, lr=5e-3, device=device)

    print(f"\n--- Training Continuous Monolithic (Cont-Mono) ---", flush=True)
    train_continuous_monolithic(cont_mono, train_loader, num_epochs=epochs, lr=5e-3, device=device)

    # 6. Evaluations
    print(f"\n--- Running Full Evaluation Suite ---", flush=True)
    results = {
        'config': cfg,
        'alpha': alpha,
        'seed': seed,
        'neo_train_time': neo_train_time,
        'methods': {}
    }

    # Helper evaluation dict
    def run_all_evals(model_name, eval_fn):
        res = {}
        # ID test
        id_eval = eval_fn(id_loader, K=cfg.get('k_eval_id', 4))
        res['id_self_ex'] = id_eval['self_explain']
        res['id_transf'] = id_eval['transferability']

        # Comp OOD test
        if comp_loader:
            comp_eval = eval_fn(comp_loader, K=cfg.get('k_eval_comp', 4))
            res['comp_self_ex'] = comp_eval['self_explain']
            res['comp_transf'] = comp_eval['transferability']
        else:
            res['comp_self_ex'] = None
            res['comp_transf'] = None

        # Length OOD test
        len_eval = eval_fn(len_loader, K=cfg.get('k_eval_length', 10))
        res['length_self_ex'] = len_eval['self_explain']
        res['length_transf'] = len_eval['transferability']

        return res

    # Evaluate Disc-Mono
    print("Evaluating Disc-Mono...", flush=True)
    results['methods']['Disc-Mono'] = run_all_evals(
        'Disc-Mono',
        lambda dl, K: evaluate_baseline_on_dataset(disc_mono, dl, device=device)
    )

    # Evaluate Cont-Mono
    print("Evaluating Cont-Mono...", flush=True)
    results['methods']['Cont-Mono'] = run_all_evals(
        'Cont-Mono',
        lambda dl, K: evaluate_baseline_on_dataset(cont_mono, dl, device=device, optimize_test_time=False)
    )

    # Evaluate Cont-Mono-Opt (5 steps optimization)
    print("Evaluating Cont-Mono-Opt...", flush=True)
    results['methods']['Cont-Mono-Opt'] = run_all_evals(
        'Cont-Mono-Opt',
        lambda dl, K: evaluate_baseline_on_dataset(cont_mono, dl, device=device, optimize_test_time=True)
    )

    # Evaluate NEO (Greedy)
    print("Evaluating NEO (Greedy)...", flush=True)
    results['methods']['NEO'] = run_all_evals(
        'NEO',
        lambda dl, K: evaluate_model_on_dataset(neo, dl, K=K, device=device, use_tts=False)
    )

    # Evaluate NEO-S (select@B)
    tts_b = cfg.get('tts_budget', 64)
    print(f"Evaluating NEO-S (select@{tts_b})...", flush=True)
    results['methods']['NEO-S'] = run_all_evals(
        'NEO-S',
        lambda dl, K: evaluate_model_on_dataset(neo, dl, K=K, device=device, use_tts=True, tts_budget=tts_b)
    )

    # Action Primitiveness & Codebook Alignment
    neo_primitiveness = compute_action_primitiveness(neo, grid_size=10, device=device, boundary=boundary)
    neo_alignment = compute_code_primitive_alignment(neo, grid_size=10, device=device, boundary=boundary)
    results['neo_primitiveness'] = neo_primitiveness
    results['neo_alignment_matrix'] = neo_alignment.tolist()

    print("\n" + "=" * 50, flush=True)
    print(f"RESULTS FOR alpha = {alpha:.2f} (Seed {seed}, Boundary {boundary}):", flush=True)
    print(f"Action Primitiveness: {neo_primitiveness:.3f}", flush=True)
    for m, m_res in results['methods'].items():
        comp_str = f"Comp: {m_res['comp_transf']:.3f}" if m_res['comp_transf'] is not None else "Comp: N/A"
        print(f"  {m:15s} | ID: {m_res['id_transf']:.3f} | {comp_str} | Length: {m_res['length_transf']:.3f}", flush=True)
    print("=" * 50, flush=True)

    # Save to JSON
    os.makedirs(os.path.join(repo_root, 'results'), exist_ok=True)
    prefix = f"ablation_{boundary}_" if boundary != 'clamp' else ""
    out_file = os.path.join(repo_root, 'results', f"{prefix}gridworld_alpha{int(alpha*100):03d}_seed{seed}.json")
    with open(out_file, 'w') as out_f:
        json.dump(results, out_f, indent=2)
    print(f"Saved results to {out_file}", flush=True)

    return results



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help="Path to config YAML")
    parser.add_argument('--epochs', type=int, default=None, help="Override epoch count")
    parser.add_argument('--samples', type=int, default=None, help="Override sample count")
    parser.add_argument('--seed', type=int, default=None, help="Override random seed")
    parser.add_argument('--boundary', type=str, default='clamp', choices=['clamp', 'wrap'], help="Boundary condition")
    args = parser.parse_args()

    run_experiment(args.config, override_epochs=args.epochs, override_samples=args.samples, seed_override=args.seed, boundary=args.boundary)
