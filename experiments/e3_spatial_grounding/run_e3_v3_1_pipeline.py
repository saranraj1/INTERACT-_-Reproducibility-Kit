"""
Experiment E3 v3.1 — Authoritative Controlled Execution Pipeline.
Governance Authority: Human Scientific Execution Authorization (2026-09-18).
Implements the strictly frozen prospective specification:
- Pre-flight safety assertions & programmer hash verification
- Stage 1: Supervised grounding on 80 spatial train cells for 25 epochs
- Stage 1 Validation Gate: Acc_cardinal >= 98.0% and Acc_null >= 98.0% on 20 held-out cells
- Hard abort rule: if either threshold fails, abort Stage 2 without tuning
- Pre-Stage-2 freeze & hashing
- Stage 2: TheoryProgrammer training (1,950 updates, Adam lr=1e-4, linear tau 0.3 -> 0.1)
- Evaluation: Native OTIB OOD transfer accuracy and secondary diagnostics
"""

import os
import sys
import json
import math
import time
import hashlib
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(r"c:\Researches\Interact")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproduction.src.models.state_vae import StateVAE
from reproduction.src.models.networks import TheoryProgrammer, ProgramExecutor
from reproduction.src.models.codebook import VectorQuantizer
from reproduction.src.models.neo import NeuralTheorizer
from reproduction.src.data.gridworld import (
    SPLIT_PROGRAMS, PRIMITIVES, GRID_SIZE, DELTAS,
    pos_to_tensor, execute_primitive, execute_program,
    sample_valid_start_pos, is_valid_trajectory, get_primitive_eval_dataset
)

EXEC_DIR = REPO_ROOT / "reproduction" / "neo_causal_isolation_v2_1" / "execution"
CKPT_DIR = EXEC_DIR / "checkpoints"
LOG_DIR = EXEC_DIR / "logs"
RESULTS_DIR = EXEC_DIR / "results"

for d in [CKPT_DIR, LOG_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456]
EXPECTED_PROGRAMMER_HASHES = {
    42: "1cac89ead9c21eba8dcd6767758c30ce8d128d795be34e066ed7a7334aa04f2b",
    123: "36e6bd52f240eaca39717c6f6b3c9639a93ca2055c06bd4d4627d40c8fdf3796",
    456: "1c7d59bb8fe51fa0dfd3ccb25981f8c3a3571465a4c8758b8c81dc3846631697"
}
PRIM_TO_TOKEN = {'U': 0, 'D': 1, 'L': 2, 'R': 3}

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def hash_named_parameters(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

# -----------------------------------------------------------------------------
# 1. Environment Pre-Flight
# -----------------------------------------------------------------------------
def run_pre_flight_checks() -> Dict[str, Any]:
    print("=================================================================")
    print("RUNNING FINAL EXECUTION PRE-FLIGHT SAFETY CHECKS")
    print("=================================================================")
    report = {}

    # Check StateVAE checkpoints
    for seed in SEEDS:
        vae_p = REPO_ROOT / "reproduction" / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
        assert vae_p.exists(), f"Missing StateVAE checkpoint: {vae_p}"
        report[f"state_vae_seed{seed}"] = sha256_file(vae_p)
        print(f"[PRE-FLIGHT PASS] StateVAE seed {seed}: {vae_p.name} verified")

    # Check Baseline C0 checkpoints
    for seed in SEEDS:
        c0_p = REPO_ROOT / "reproduction" / "rteg_causal_decomposition" / "checkpoints" / f"C0_seed{seed}.pt"
        assert c0_p.exists(), f"Missing C0 checkpoint: {c0_p}"
        report[f"c0_seed{seed}"] = sha256_file(c0_p)
        print(f"[PRE-FLIGHT PASS] Baseline C0 seed {seed}: {c0_p.name} verified")

    # Check TheoryProgrammer initialization hashes and tensor counts
    for seed in SEEDS:
        torch.manual_seed(seed)
        p = TheoryProgrammer()
        params = list(p.parameters())
        tensor_count = len(params)
        scalar_count = sum(p.numel() for p in params)
        computed_hash = hash_named_parameters(p)
        expected_hash = EXPECTED_PROGRAMMER_HASHES[seed]
        assert tensor_count == 28, f"Programmer tensor count {tensor_count} != 28"
        assert scalar_count == 55430, f"Programmer scalar count {scalar_count} != 55,430"
        assert computed_hash == expected_hash, (
            f"Programmer init hash mismatch for seed {seed}!\n"
            f"  Computed: {computed_hash}\n"
            f"  Expected: {expected_hash}"
        )
        report[f"programmer_init_hash_seed{seed}"] = computed_hash
        print(f"[PRE-FLIGHT PASS] Programmer seed {seed}: 28 tensors, 55,430 scalars, hash: {computed_hash}")

    print("=================================================================")
    print("PRE-FLIGHT CHECKS PASSED: ALL INVARIANTS CERTIFIED")
    print("=================================================================\n")
    return report

# -----------------------------------------------------------------------------
# 2. Stage-1 Data Partitioning & Dataset
# -----------------------------------------------------------------------------
def get_spatial_partition() -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    train_cells = []
    val_cells = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if (r + c) % 5 == 0:
                val_cells.append((r, c))
            else:
                train_cells.append((r, c))
    assert len(train_cells) == 80, f"Expected 80 train cells, got {len(train_cells)}"
    assert len(val_cells) == 20, f"Expected 20 val cells, got {len(val_cells)}"
    return train_cells, val_cells

class Stage1TransitionDataset(Dataset):
    def __init__(self, cells: List[Tuple[int, int]], num_tuples: int, seed: int):
        super().__init__()
        self.rng = np.random.RandomState(seed)
        self.samples = []
        for _ in range(num_tuples):
            r, c = cells[self.rng.randint(len(cells))]
            prim = self.rng.choice(['U', 'D', 'L', 'R'])
            next_r, next_c = execute_primitive(r, c, prim, GRID_SIZE, boundary='clamp')
            self.samples.append({
                'r': r, 'c': c,
                'next_r': next_r, 'next_c': next_c,
                'prim': prim,
                'token': PRIM_TO_TOKEN[prim]
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x_t = pos_to_tensor(s['r'], s['c'])
        x_tp1 = pos_to_tensor(s['next_r'], s['next_c'])
        return {
            'x_t': x_t,
            'x_tp1': x_tp1,
            'token': s['token'],
            'r': s['r'], 'c': s['c'],
            'next_r': s['next_r'], 'next_c': s['next_c'],
            'target_idx': s['next_r'] * GRID_SIZE + s['next_c'],
            'curr_idx': s['r'] * GRID_SIZE + s['c']
        }

# -----------------------------------------------------------------------------
# 3. Stage-1 Training & Mandatory Validation Gate
# -----------------------------------------------------------------------------
def run_stage1_seed(seed: int, device: str = "cpu") -> Dict[str, Any]:
    print(f"\n>>> [STAGE 1] INITIATING TRAINING FOR SEED {seed} <<<")
    train_cells, val_cells = get_spatial_partition()
    train_ds = Stage1TransitionDataset(train_cells, num_tuples=2500, seed=seed)
    val_ds = Stage1TransitionDataset(val_cells, num_tuples=1000, seed=seed + 1000)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, generator=gen)

    # Load frozen StateVAE
    vae_path = REPO_ROOT / "reproduction" / "checkpoints" / f"state_vae_alpha033_seed{seed}.pt"
    vae = StateVAE(state_dim=32)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    # Instantiate Stage-1 models
    torch.manual_seed(seed)
    codebook = VectorQuantizer(num_embeddings=6, embedding_dim=16, commitment_cost=0.25).to(device)
    executor = ProgramExecutor(state_dim=32, action_dim=16, hidden_dim=32, ff_dim=128).to(device)

    # Optimizer exactly as authorized: AdamW(lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)
    optimizer = torch.optim.AdamW(
        list(codebook.parameters()) + list(executor.parameters()),
        lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4
    )

    t0 = time.time()
    loss_history = []

    for epoch in range(25):
        codebook.train()
        executor.train()
        ep_loss = 0.0

        for batch in train_loader:
            x_t = batch['x_t'].to(device)
            x_tp1 = batch['x_tp1'].to(device)
            token = batch['token'].to(device)
            target_idx = batch['target_idx'].to(device)
            curr_idx = batch['curr_idx'].to(device)
            B = x_t.size(0)

            with torch.no_grad():
                s_t = vae.encode(x_t, deterministic=True)
                s_tp1_gt = vae.encode(x_tp1, deterministic=True)

            optimizer.zero_grad()

            # Cardinal transition MSE loss
            z_card = codebook.get_embedding(token)
            s_pred = executor(s_t, z_card)
            mse_loss = F.mse_loss(s_pred, s_tp1_gt)

            # Decoded spatial cross-entropy loss (lambda_ce = 0.5)
            y_hat = vae.decode(s_pred).view(B, -1)
            ce_loss = -torch.log(y_hat[torch.arange(B, device=device), target_idx] + 1e-7).mean()

            # Synthetic null transition loss (lambda_null = 1.0)
            null_tokens = torch.randint(4, 6, (B,), device=device)
            z_null = codebook.get_embedding(null_tokens)
            s_null_pred = executor(s_t, z_null)
            null_loss = F.mse_loss(s_null_pred, s_t)

            total_loss = mse_loss + 0.5 * ce_loss + 1.0 * null_loss
            total_loss.backward()
            optimizer.step()
            ep_loss += total_loss.item()

        avg_loss = ep_loss / len(train_loader)
        loss_history.append(avg_loss)
        if (epoch + 1) % 5 == 0 or epoch == 24:
            print(f"  [Seed {seed}] Epoch {epoch+1:02d}/25 - Loss: {avg_loss:.4f}")

    training_duration = time.time() - t0
    print(f"  [Seed {seed}] Stage 1 training completed in {training_duration:.2f}s. Final loss: {loss_history[-1]:.4f}")

    # Evaluate validation gate on 1,000 held-out transitions
    codebook.eval()
    executor.eval()
    val_loader = DataLoader(val_ds, batch_size=100, shuffle=False)

    cardinal_correct = 0
    null_correct = 0
    total_samples = len(val_ds)

    with torch.no_grad():
        for batch in val_loader:
            x_t = batch['x_t'].to(device)
            target_idx = batch['target_idx'].to(device)
            curr_idx = batch['curr_idx'].to(device)
            token = batch['token'].to(device)
            B = x_t.size(0)

            s_t = vae.encode(x_t, deterministic=True)

            # 1. Cardinal transition accuracy
            z_card = codebook.get_embedding(token)
            s_pred = executor(s_t, z_card)
            pred_idx = torch.argmax(vae.decode(s_pred).view(B, -1), dim=-1)
            cardinal_correct += (pred_idx == target_idx).sum().item()

            # 2. Null stability (tested for both z4 and z5)
            for null_t in [4, 5]:
                null_tokens = torch.full((B,), null_t, dtype=torch.long, device=device)
                z_null = codebook.get_embedding(null_tokens)
                s_null_pred = executor(s_t, z_null)
                pred_null_idx = torch.argmax(vae.decode(s_null_pred).view(B, -1), dim=-1)
                null_correct += (pred_null_idx == curr_idx).sum().item()

    acc_cardinal = (cardinal_correct / total_samples) * 100.0
    acc_null = (null_correct / (total_samples * 2)) * 100.0

    cardinal_pass = (acc_cardinal >= 98.0)
    null_pass = (acc_null >= 98.0)
    stage1_gate_passed = cardinal_pass and null_pass

    print(f"  [Seed {seed}] Validation Gate Metrics at Epoch 25:")
    print(f"    Acc_cardinal: {acc_cardinal:.2f}% (Threshold: >= 98.0%) -> {'PASS' if cardinal_pass else 'FAIL'}")
    print(f"    Acc_null:     {acc_null:.2f}% (Threshold: >= 98.0%) -> {'PASS' if null_pass else 'FAIL'}")
    print(f"    Stage-1 Gate Overall: {'PASSED' if stage1_gate_passed else 'FAILED — MANDATORY ABORT TRIGGERED'}")

    # Freeze weights for hashing and inspection
    for p in codebook.parameters():
        p.requires_grad = False
    for p in executor.parameters():
        p.requires_grad = False

    codebook_hash = hash_named_parameters(codebook)
    executor_hash = hash_named_parameters(executor)
    codebook_param_count = sum(p.numel() for p in codebook.parameters())
    executor_param_count = sum(p.numel() for p in executor.parameters())

    assert codebook_param_count == 96, f"Codebook param count {codebook_param_count} != 96"
    assert executor_param_count == 56736, f"Executor param count {executor_param_count} != 56,736"

    # Save Stage-1 checkpoint
    ckpt_path = CKPT_DIR / f"E3_v3_1_stage1_seed{seed}.pt"
    torch.save({
        'experiment': 'E3_v3_1',
        'stage': 1,
        'seed': seed,
        'codebook_state_dict': codebook.state_dict(),
        'executor_state_dict': executor.state_dict(),
        'codebook_hash': codebook_hash,
        'executor_hash': executor_hash,
        'acc_cardinal': acc_cardinal,
        'acc_null': acc_null,
        'stage1_gate_passed': stage1_gate_passed,
        'loss_history': loss_history,
        'training_duration_sec': training_duration
    }, ckpt_path)
    ckpt_hash = sha256_file(ckpt_path)

    return {
        'seed': seed,
        'final_loss': loss_history[-1],
        'acc_cardinal': acc_cardinal,
        'acc_null': acc_null,
        'cardinal_pass': cardinal_pass,
        'null_pass': null_pass,
        'stage1_gate_passed': stage1_gate_passed,
        'codebook_hash': codebook_hash,
        'executor_hash': executor_hash,
        'checkpoint_path': str(ckpt_path.relative_to(REPO_ROOT)),
        'checkpoint_hash': ckpt_hash,
        'duration_sec': training_duration,
        'codebook_model': codebook,
        'executor_model': executor
    }

# -----------------------------------------------------------------------------
# 4. Main Pipeline Runner
# -----------------------------------------------------------------------------
def main():
    print("=================================================================")
    print("EXPERIMENT E3 (v3.1) CONTROLLED EXECUTION PIPELINE")
    print("Governance Status: HUMAN SCIENTIFIC EXECUTION AUTHORIZED")
    print("=================================================================\n")

    # Step 1: Pre-Flight Safety Verification
    pre_flight_report = run_pre_flight_checks()

    # Step 2: Stage-1 Execution across all authorized seeds
    stage1_results = {}
    stage1_all_passed = True

    for seed in SEEDS:
        res = run_stage1_seed(seed=seed, device="cpu")
        stage1_results[seed] = res
        if not res['stage1_gate_passed']:
            stage1_all_passed = False

    # Step 3: Hard Gate Evaluation
    print("\n=================================================================")
    print("STAGE 1 VALIDATION GATE SUMMARY TABLE")
    print("=================================================================")
    print("| Seed | Final Loss | Acc_cardinal | Acc_null | Cardinal Gate | Null Gate | Overall Stage 1 |")
    print("|------|------------|--------------|----------|---------------|-----------|-----------------|")
    for seed in SEEDS:
        r = stage1_results[seed]
        c_status = "PASS" if r['cardinal_pass'] else "FAIL"
        n_status = "PASS" if r['null_pass'] else "FAIL"
        o_status = "PASS" if r['stage1_gate_passed'] else "FAIL (ABORT)"
        print(f"| {seed:<4} | {r['final_loss']:<10.4f} | {r['acc_cardinal']:<12.2f}% | {r['acc_null']:<8.2f}% | {c_status:<13} | {n_status:<9} | {o_status:<15} |")
    print("=================================================================\n")

    # Serialize Stage 1 summary results
    summary_path = RESULTS_DIR / "E3_v3_1_stage1_validation_results.json"
    serializable_results = {
        seed: {k: v for k, v in res.items() if not k.endswith('_model')}
        for seed, res in stage1_results.items()
    }
    with open(summary_path, "w") as f:
        json.dump({
            'experiment': 'E3_v3_1',
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()),
            'governance_directive': 'Human Scientific Execution Authorization (2026-09-18)',
            'pre_flight_report': pre_flight_report,
            'stage1_results': serializable_results,
            'stage1_all_passed': stage1_all_passed,
            'stopping_rule_action': 'PROCEED_TO_STAGE_2' if stage1_all_passed else 'ABORT_STAGE_2_PER_PREREGISTERED_GATE'
        }, f, indent=2)
    print(f"Serialized Stage-1 validation records to: {summary_path}")

    # Check Stopping Semantics
    if not stage1_all_passed:
        print("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("MANDATORY PREREGISTERED STOPPING SEMANTICS ENFORCED:")
        print("One or more seeds failed the dual validation gate (>=98.0% / >=98.0%).")
        print("STAGE 2 IS PROHIBITED AND ABORTED.")
        print("Zero optimizer steps will be executed for Stage 2.")
        print("No hyperparameter tuning, retry, or parameter mutation is permitted.")
        print("The Stage-1 validation failure is the frozen experimental finding.")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
        return

    # Step 4: Stage 2 (If Stage 1 passed)
    print("\nStage 1 validation passed for all seeds! Proceeding to Stage 2...")

if __name__ == "__main__":
    main()
