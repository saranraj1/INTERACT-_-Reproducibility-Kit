"""
Main GridWorld Benchmark Experiment Runner.
Executes complete evaluation across:
- Methods: NEO, NEO-S (select@B), Disc-Mono, Cont-Mono, Cont-Mono-Opt
- Splits: In-Distribution, Compositional OOD, Length OOD
- Metrics: Self-Explainability, Transferability, Action Primitiveness, Alignment Matrix
"""

import argparse
import copy
import json
import os
import sys
import time
from typing import Any, Dict, Optional

import torch
import yaml
from torch.utils.data import DataLoader

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.data.gridworld import (
    SPLIT_PROGRAMS,
    GridWorldDataset,
    generate_length_ood_programs,
)
from src.evaluation.evaluator import evaluate_baseline_on_dataset, evaluate_model_on_dataset
from src.evaluation.metrics import compute_action_primitiveness, compute_code_primitive_alignment
from src.models.baselines import ContinuousMonolithic, DiscreteMonolithic
from src.models.neo import NeuralTheorizer
from src.models.state_vae import StateVAE
from src.training.trainer import NEOTrainer, pretrain_state_vae
from src.utils.paths import resolve_reproduction_root
from src.utils.seeding import set_global_seed


REQUIRED_CONFIG_KEYS = {
    "experiment_name", "seed", "domain", "alpha",
    "grid_size", "state_dim", "action_dim", "hidden_dim", "ff_dim", "dropout",
    "codebook_size", "k_train", "k_eval_id", "k_eval_comp", "k_eval_length",
    "learning_rate", "policy_lr_scale", "transition_lr_scale", "weight_decay",
    "batch_size", "max_epochs", "warmup_ratio", "min_lr_ratio",
    "commitment_cost", "gumbel_tau_start", "gumbel_tau_end",
    "lambda_rec", "lambda_grounding", "lambda_vq", "lambda_mdl",
    "num_train", "num_id_test", "num_comp_test", "num_length_test",
    "tts_budget", "tts_temperature",
}


def validate_experiment_config(cfg: Dict[str, Any]) -> None:
    """Enforce exact config schema so unknown or misnamed YAML keys fail loudly."""
    unknown = set(cfg.keys()) - REQUIRED_CONFIG_KEYS
    missing = REQUIRED_CONFIG_KEYS - set(cfg.keys())
    if unknown:
        raise ValueError(f"Unknown configuration keys in YAML: {sorted(unknown)}")
    if missing:
        raise ValueError(f"Missing required configuration keys in YAML: {sorted(missing)}")


def _clone_frozen_vae(state_vae: StateVAE) -> StateVAE:
    """Create an isolated frozen copy of a pretrained StateVAE so baselines cannot mutate shared state."""
    cloned = copy.deepcopy(state_vae)
    cloned.eval()
    for p in cloned.parameters():
        p.requires_grad = False
    return cloned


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


def run_experiment(
    config_path: str,
    override_epochs: Optional[int] = None,
    override_samples: Optional[int] = None,
    seed_override: Optional[int] = None,
    boundary: str = 'clamp',
    output_dir: Optional[str] = None,
):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    validate_experiment_config(cfg)

    seed = seed_override if seed_override is not None else int(cfg['seed'])
    set_global_seed(seed)

    alpha = float(cfg['alpha'])
    grid_size = int(cfg['grid_size'])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== Starting GridWorld Experiment: alpha={alpha} | Seed={seed} | Boundary={boundary} | Device={device} ===")

    # 1. Dataset generation with isolated deterministic RNG seeds
    train_progs = SPLIT_PROGRAMS[alpha]['train']
    comp_progs = SPLIT_PROGRAMS[alpha]['comp_ood']
    length_progs = generate_length_ood_programs(num_programs=100, min_len=4, max_len=8, seed=seed + 100)

    n_train = override_samples if override_samples is not None else int(cfg['num_train'])
    if override_samples is not None:
        n_id = min(int(cfg['num_id_test']), max(1, n_train // 5))
        n_comp = min(int(cfg['num_comp_test']), max(1, n_train // 5)) if comp_progs else 0
        n_len = min(int(cfg['num_length_test']), max(1, n_train // 5))
    else:
        n_id = int(cfg['num_id_test'])
        n_comp = int(cfg['num_comp_test']) if comp_progs else 0
        n_len = int(cfg['num_length_test'])

    cfg['actual_num_train'] = n_train
    cfg['actual_num_id_test'] = n_id
    cfg['actual_num_comp_test'] = n_comp
    cfg['actual_num_length_test'] = n_len
    cfg['actual_seed'] = seed
    cfg['actual_boundary'] = boundary

    train_ds = GridWorldDataset(train_progs, num_samples=n_train, grid_size=grid_size, is_evaluation=False, boundary=boundary, seed=seed)
    id_test_ds = GridWorldDataset(train_progs, num_samples=n_id, grid_size=grid_size, is_evaluation=True, boundary=boundary, seed=seed + 1)
    comp_test_ds = GridWorldDataset(comp_progs, num_samples=n_comp, grid_size=grid_size, is_evaluation=True, boundary=boundary, seed=seed + 2) if (comp_progs and n_comp > 0) else None
    len_test_ds = GridWorldDataset(length_progs, num_samples=n_len, grid_size=grid_size, is_evaluation=True, boundary=boundary, seed=seed + 3)

    batch_size = int(cfg['batch_size'])
    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=dl_gen)
    id_loader = DataLoader(id_test_ds, batch_size=64)
    comp_loader = DataLoader(comp_test_ds, batch_size=64) if comp_test_ds else None
    len_loader = DataLoader(len_test_ds, batch_size=64)

    # 2. State VAE pretraining
    state_vae = StateVAE(state_dim=int(cfg['state_dim']), beta=1e-5)
    vae_epochs = 50
    pretrain_state_vae(state_vae, train_loader, num_epochs=vae_epochs, lr=5e-3, device=device, grid_size=grid_size)

    # 3. Model Initializations (each baseline receives an isolated frozen copy of state_vae)
    epochs = override_epochs if override_epochs is not None else int(cfg['max_epochs'])
    cfg['actual_epochs'] = epochs

    neo = NeuralTheorizer(
        state_vae=_clone_frozen_vae(state_vae),
        state_dim=int(cfg['state_dim']),
        action_dim=int(cfg['action_dim']),
        hidden_dim=int(cfg['hidden_dim']),
        ff_dim=int(cfg['ff_dim']),
        num_primitives=int(cfg['codebook_size']),
        commitment_cost=float(cfg['commitment_cost']),
        lambda_mdl=float(cfg['lambda_mdl']),
    )

    disc_mono = DiscreteMonolithic(
        state_vae=_clone_frozen_vae(state_vae),
        state_dim=int(cfg['state_dim']),
        action_dim=int(cfg['action_dim']),
        hidden_dim=int(cfg['hidden_dim']),
        ff_dim=int(cfg['ff_dim']),
        codebook_size=36,
        commitment_cost=float(cfg['commitment_cost']),
    )

    cont_mono = ContinuousMonolithic(
        state_vae=_clone_frozen_vae(state_vae),
        state_dim=int(cfg['state_dim']),
        action_dim=int(cfg['action_dim']),
        hidden_dim=int(cfg['hidden_dim']),
        ff_dim=int(cfg['ff_dim']),
        beta=0.01,
    )

    # 4. Training NEO
    print(f"\n--- Training NEO for {epochs} epochs ---")
    neo_trainer = NEOTrainer(
        model=neo,
        lr=float(cfg['learning_rate']),
        policy_lr_scale=float(cfg['policy_lr_scale']),
        transition_lr_scale=float(cfg['transition_lr_scale']),
        weight_decay=float(cfg['weight_decay']),
        tau_start=float(cfg['gumbel_tau_start']),
        tau_end=float(cfg['gumbel_tau_end']),
        lambda_rec=float(cfg['lambda_rec']),
        lambda_vq=float(cfg['lambda_vq']),
        lambda_grounding=float(cfg['lambda_grounding']),
        warmup_ratio=float(cfg['warmup_ratio']),
        min_lr_ratio=float(cfg['min_lr_ratio']),
        device=device,
    )

    t0 = time.time()
    for ep in range(epochs):
        ep_metrics = neo_trainer.train_epoch(train_loader, epoch=ep, total_epochs=epochs, K=int(cfg['k_train']))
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
    tts_b = int(cfg['tts_budget'])
    tts_temp = float(cfg['tts_temperature'])
    print(f"Evaluating NEO-S (select@{tts_b}, T={tts_temp})...", flush=True)
    results['methods']['NEO-S'] = run_all_evals(
        'NEO-S',
        lambda dl, K: evaluate_model_on_dataset(
            neo, dl, K=K, device=device, use_tts=True, tts_budget=tts_b, tts_temperature=tts_temp
        )
    )

    # Action Primitiveness & Codebook Alignment
    neo_primitiveness = compute_action_primitiveness(neo, grid_size=grid_size, device=device, boundary=boundary)
    neo_alignment = compute_code_primitive_alignment(neo, grid_size=grid_size, device=device, boundary=boundary)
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
    target_dir = output_dir if output_dir else str(resolve_reproduction_root() / 'results')
    os.makedirs(target_dir, exist_ok=True)
    prefix = f"ablation_{boundary}_" if boundary != 'clamp' else ""
    out_file = os.path.join(target_dir, f"{prefix}gridworld_alpha{int(alpha*100):03d}_seed{seed}.json")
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
    parser.add_argument('--output-dir', type=str, default=None, help="Optional output directory for JSON results")
    args = parser.parse_args()

    run_experiment(
        args.config,
        override_epochs=args.epochs,
        override_samples=args.samples,
        seed_override=args.seed,
        boundary=args.boundary,
        output_dir=args.output_dir,
    )
