"""
Smoke Test Runner (Fifth Task).
Verifies:
1. Environment & module imports
2. GridWorld dataset generation & split construction
3. State VAE pretraining & reconstruction
4. NEO model initialization & forward unroll
5. MDL length selection & loss computation
6. Backward pass & parameter updates
7. Greedy inference (Algorithm 2)
8. Test-time scaling NEO-S (Algorithm 3)
9. Baselines initialization & forward pass
10. Action Primitiveness & Alignment matrix
"""

import sys
import os
import torch
from torch.utils.data import DataLoader

# Add reproduction root to sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.data.gridworld import (
    SPLIT_PROGRAMS,
    GridWorldDataset,
    generate_length_ood_programs,
    get_primitive_eval_dataset
)
from src.models.state_vae import StateVAE
from src.models.neo import NeuralTheorizer
from src.models.baselines import DiscreteMonolithic, ContinuousMonolithic
from src.training.trainer import pretrain_state_vae, NEOTrainer
from src.evaluation.evaluator import evaluate_model_on_dataset
from src.evaluation.metrics import compute_action_primitiveness, compute_code_primitive_alignment
from src.utils.seeding import set_global_seed


def main():
    set_global_seed(42)
    print("=" * 60)
    print("STEP 1: Checking imports and PyTorch device...")
    device = "cpu"
    print(f"Device: {device} | PyTorch version: {torch.__version__}")

    print("=" * 60)
    print("STEP 2: Generating smoke dataset splits for alpha=0.33...")
    train_progs = SPLIT_PROGRAMS[0.33]['train']
    comp_progs = SPLIT_PROGRAMS[0.33]['comp_ood']
    length_progs = generate_length_ood_programs(num_programs=10, min_len=4, max_len=6, seed=142)

    train_ds = GridWorldDataset(train_progs, num_samples=128, is_evaluation=False, seed=42)
    id_eval_ds = GridWorldDataset(train_progs, num_samples=32, is_evaluation=True, seed=43)
    comp_eval_ds = GridWorldDataset(comp_progs, num_samples=32, is_evaluation=True, seed=44)
    len_eval_ds = GridWorldDataset(length_progs, num_samples=32, is_evaluation=True, seed=45)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
    id_loader = DataLoader(id_eval_ds, batch_size=16)
    comp_loader = DataLoader(comp_eval_ds, batch_size=16)
    len_loader = DataLoader(len_eval_ds, batch_size=16)
    print(f"Dataset generated: Train={len(train_ds)}, ID={len(id_eval_ds)}, Comp={len(comp_eval_ds)}, Len={len(len_eval_ds)}")

    print("=" * 60)
    print("STEP 3: Initializing and Pretraining State VAE...")
    state_vae = StateVAE(state_dim=32, beta=1e-5)
    pretrain_state_vae(state_vae, train_loader, num_epochs=3, lr=5e-3, device=device)

    # Test reconstruction
    test_batch = next(iter(train_loader))
    x_test = test_batch['x'][:4]
    with torch.no_grad():
        recon_test, _, _, _ = state_vae(x_test)
    print(f"State VAE reconstruction MSE: {torch.mean((recon_test - x_test)**2).item():.6f}")

    print("=" * 60)
    print("STEP 4: Initializing NEO Model and Forward Pass...")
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

    out = neo.forward_train(test_batch['x'], test_batch['y'], K=4, temperature=0.3)
    print(f"Forward pass successful! Selected k* distribution: {torch.bincount(out['k_star'], minlength=5).tolist()}")
    print(f"VQ loss: {out['vq_loss'].item():.6f}")

    print("=" * 60)
    print("STEP 5: Running 2 Training Epochs with NEOTrainer...")
    trainer = NEOTrainer(
        model=neo,
        lr=1e-3,
        policy_lr_scale=0.25,
        transition_lr_scale=1.0,
        device=device
    )
    for ep in range(2):
        metrics = trainer.train_epoch(train_loader, epoch=ep, total_epochs=2, K=4)
        print(f"Epoch {ep+1}: Loss={metrics['loss']:.5f}, Rec={metrics['rec_loss']:.5f}, Grounding={metrics['grounding_loss']:.5f}")

    print("=" * 60)
    print("STEP 6: Testing Greedy Transfer Evaluation (Algorithm 2)...")
    id_res = evaluate_model_on_dataset(neo, id_loader, K=4, device=device, use_tts=False)
    print(f"Greedy ID Eval -> Self-Ex: {id_res['self_explain']:.3f}, Transf: {id_res['transferability']:.3f}")

    print("=" * 60)
    print("STEP 7: Testing NEO-S (select@B, Algorithm 3)...")
    tts_res = evaluate_model_on_dataset(neo, id_loader, K=4, device=device, use_tts=True, tts_budget=8)
    print(f"NEO-S (B=8) ID Eval -> Self-Ex: {tts_res['self_explain']:.3f}, Transf: {tts_res['transferability']:.3f}")

    print("=" * 60)
    print("STEP 8: Testing Action Primitiveness & Codebook Alignment...")
    prim_score = compute_action_primitiveness(neo, grid_size=10, device=device)
    align_matrix = compute_code_primitive_alignment(neo, grid_size=10, device=device)
    print(f"Action Primitiveness score: {prim_score:.3f}")
    print(f"Alignment Matrix shape: {align_matrix.shape}")
    print("Alignment Matrix:")
    print(align_matrix)

    print("=" * 60)
    print("STEP 9: Testing Baselines (Disc-Mono & Cont-Mono)...")
    disc_mono = DiscreteMonolithic(state_vae=state_vae, codebook_size=36)
    cont_mono = ContinuousMonolithic(state_vae=state_vae)

    disc_out = disc_mono.forward_train(test_batch['x'], test_batch['y'])
    cont_out = cont_mono.forward_train(test_batch['x'], test_batch['y'])
    print(f"Disc-Mono loss: {disc_out['loss'].item():.5f}")
    print(f"Cont-Mono loss: {cont_out['loss'].item():.5f}")

    print("=" * 60)
    print("SMOKE TEST COMPLETED SUCCESSFULLY! ALL 10 PHASES OPERATIONAL.")
    print("=" * 60)


if __name__ == '__main__':
    main()
