"""
Script to generate the official INTERACT1A_FROZEN_MANIFEST.json.
Encodes immutable metadata, file hashes, parameters, and provenance status.
"""

import os
import sys
import json
import hashlib

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
results_dir = os.path.join(repo_root, 'results', 'interact1a')
ckpt_dir = os.path.join(repo_root, 'checkpoints')


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def main():
    frozen_manifest = {
        "experiment_id": "INTERACT-1A",
        "protocol_version": "1.0 (Immutable)",
        "freeze_timestamp": "2026-09-10T14:30:00",
        "status": "FROZEN",
        "seeds": [42, 123, 456],
        "alpha": 0.33,
        "num_train": 3000,
        "epochs": 35,
        "device": "cpu",
        "architecture": "NeuralTheorizer (StateVAE + TheoryProgrammer + VectorQuantizer + ProgramExecutor)",
        "intervention_definition": {
            "affected_primitive": "move_right",
            "original_vector": [0, 1],
            "intervened_vector": [0, -1],
            "untouched_primitives": ["move_up", "move_down", "move_left"],
            "mathematical_identity": "T'(s, R) == T(s, L) for all 100 states"
        },
        "primary_results": {
            "delta_seed42": 0.001676,
            "delta_seed123": -0.005761,
            "delta_seed456": -0.025042,
            "mean_delta_collateral": -0.009709,
            "sample_sd": 0.013790,
            "descriptive_se_mean": 0.007961
        },
        "epsilon_tiers": {
            "strict": 0.010,
            "primary_practical_equiv": 0.025,
            "relaxed": 0.050
        },
        "outcome_classification": "Outcome A (Localized Functional Preservation)",
        "provenance_status": "SUPPORTED BUT INCOMPLETE",
        "zero_adaptation_statement": "Zero training, fine-tuning, optimizer updates, loss backward passes, or parameter alterations were executed during INTERACT-1A evaluation. All models were evaluated strictly with frozen weights in eval mode under torch.no_grad.",
        "checkpoint_hashes": {
            "neo_seed42": compute_sha256(os.path.join(ckpt_dir, "neo_alpha033_seed42.pt")),
            "neo_seed123": compute_sha256(os.path.join(ckpt_dir, "neo_alpha033_seed123.pt")),
            "neo_seed456": compute_sha256(os.path.join(ckpt_dir, "neo_alpha033_seed456.pt")),
            "vae_seed42": compute_sha256(os.path.join(ckpt_dir, "state_vae_alpha033_seed42.pt")),
            "vae_seed123": compute_sha256(os.path.join(ckpt_dir, "state_vae_alpha033_seed123.pt")),
            "vae_seed456": compute_sha256(os.path.join(ckpt_dir, "state_vae_alpha033_seed456.pt"))
        },
        "manifest_hashes": {
            "manifest_seed42": compute_sha256(os.path.join(results_dir, "manifest_seed42.json")),
            "manifest_seed123": compute_sha256(os.path.join(results_dir, "manifest_seed123.json")),
            "manifest_seed456": compute_sha256(os.path.join(results_dir, "manifest_seed456.json"))
        },
        "artifact_files": {
            "report": "INTERACT1A_REPORT.md",
            "report_sha256": compute_sha256(os.path.join(results_dir, "INTERACT1A_REPORT.md")),
            "audit": "INTERACT1A_INTEGRITY_AUDIT.md",
            "audit_sha256": compute_sha256(os.path.join(results_dir, "INTERACT1A_INTEGRITY_AUDIT.md")),
            "summary_multiseed": "summary_multiseed.json",
            "raw_tf_transitions": [
                "raw_tf_transitions_seed42.json",
                "raw_tf_transitions_seed123.json",
                "raw_tf_transitions_seed456.json"
            ],
            "raw_ol_trajectories": [
                "raw_ol_trajectories_seed42.json",
                "raw_ol_trajectories_seed123.json",
                "raw_ol_trajectories_seed456.json"
            ]
        }
    }

    manifest_path = os.path.join(results_dir, "INTERACT1A_FROZEN_MANIFEST.json")
    with open(manifest_path, 'w') as f:
        json.dump(frozen_manifest, f, indent=2)
    print(f"Saved frozen manifest to {manifest_path}")


if __name__ == '__main__':
    main()
