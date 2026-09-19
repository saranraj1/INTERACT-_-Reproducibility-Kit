"""
Theory Representation Module for INTERACT-2.
Formalizes T = <E, f_theta, q_phi, VAE_psi, M> with strict immutability contracts.
"""

from typing import Dict, Tuple, Optional, Any
import copy
import os
import torch
import torch.nn as nn
import numpy as np

from src.models.neo import NeuralTheorizer
from src.models.state_vae import StateVAE
from src.data.gridworld import pos_to_tensor, tensor_to_pos, PRIMITIVE_TO_IDX
from src.evaluation.metrics import compute_code_primitive_alignment


class Theory:
    """
    Executable Theory representation: T = <E, f_theta, q_phi, VAE_psi, M>.
    Encapsulates the discrete codebook, shared transition executor, state VAE,
    TheoryProgrammer, and action-to-code mapping.
    """

    def __init__(
        self,
        model: NeuralTheorizer,
        mapping: Dict[str, int],
        seed: int,
        device: str = "cpu"
    ):
        self.model = model
        self.mapping = dict(mapping)
        self.seed = seed
        self.device = device
        self.macro_mapping: Dict[str, Tuple[int, int]] = {}
        self.action_embeddings: Dict[str, torch.Tensor] = {}

        # Ensure all parameters are strictly non-trainable by default
        self.freeze_all_parameters()

    def freeze_all_parameters(self) -> None:
        """Enforce strict evaluation mode and parameter freeze on underlying neural models."""
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @classmethod
    def load(
        cls,
        seed: int,
        checkpoint_dir: str,
        device: str = "cpu",
        boundary: str = "clamp"
    ) -> 'Theory':
        """
        Load a strictly frozen Theory instance from verified reproduction checkpoints.
        Computes semantic mapping M from the Code-Primitive Alignment Matrix.
        """
        neo_path = os.path.join(checkpoint_dir, f"neo_alpha033_seed{seed}.pt")
        if not os.path.exists(neo_path):
            raise FileNotFoundError(f"Checkpoint not found: {neo_path}")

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

        state_dict = torch.load(neo_path, map_location=device)
        neo.load_state_dict(state_dict)
        neo.to(device)
        neo.eval()

        for p in neo.parameters():
            p.requires_grad = False

        # Compute Code-Primitive Alignment Matrix to extract modal mapping M(a)
        alignment = compute_code_primitive_alignment(neo, grid_size=10, device=device, boundary=boundary)
        mapping = {}
        for prim_char in ['U', 'R', 'D', 'L']:
            idx = PRIMITIVE_TO_IDX[prim_char]
            best_code = int(np.argmax(alignment[:, idx]))
            mapping[prim_char] = best_code

        return cls(model=neo, mapping=mapping, seed=seed, device=device)

    def clone(self) -> 'Theory':
        """
        Create an isolated copy of theory mappings and custom representations.
        Underlying neural weights remain shared and frozen.
        """
        cloned = Theory(
            model=self.model,
            mapping=dict(self.mapping),
            seed=self.seed,
            device=self.device
        )
        cloned.macro_mapping = dict(self.macro_mapping)
        cloned.action_embeddings = {k: v.clone() for k, v in self.action_embeddings.items()}
        return cloned

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic state encoding: s = encode(x)."""
        with torch.no_grad():
            return self.model.encode(x.to(self.device))

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        """Decode latent state to spatial probability distribution: p(x | s)."""
        with torch.no_grad():
            return self.model.decode(s.to(self.device))

    def get_embedding(self, code_idx: int) -> torch.Tensor:
        """
        Retrieve prototype embedding vector for code index directly from codebook.
        """
        idx_tensor = torch.tensor([code_idx], device=self.device)
        with torch.no_grad():
            return self.model.codebook.get_embedding(idx_tensor)

    def forward_step(self, s: torch.Tensor, action_char: str) -> torch.Tensor:
        """
        Execute one action step from latent state s.
        Supports atomic primitive execution, induced prototypes, and length-2 macro execution.
        """
        if action_char in self.action_embeddings:
            z = self.action_embeddings[action_char]
            return self.model.executor(s, z)
        elif action_char in self.macro_mapping:
            k1, k2 = self.macro_mapping[action_char]
            z1 = self.get_embedding(k1)
            z2 = self.get_embedding(k2)
            s_mid = self.model.executor(s, z1)
            s_next = self.model.executor(s_mid, z2)
            return s_next
        else:
            code_idx = self.mapping[action_char]
            z = self.get_embedding(code_idx)
            return self.model.executor(s, z)

    def forward_macro(self, s: torch.Tensor, k1: int, k2: int) -> torch.Tensor:
        """Explicit execution of a length-2 macro composition: s' = f_theta(f_theta(s, z_k1), z_k2)."""
        z1 = self.get_embedding(k1)
        z2 = self.get_embedding(k2)
        s_mid = self.model.executor(s, z1)
        s_next = self.model.executor(s_mid, z2)
        return s_next

    def predict_next_pos(self, state_rc: Tuple[int, int], action_char: str) -> Tuple[int, int]:
        """Predict the next grid coordinate given current position and action."""
        x_tensor = pos_to_tensor(state_rc[0], state_rc[1]).unsqueeze(0).to(self.device)
        s = self.encode(x_tensor)
        s_next = self.forward_step(s, action_char)
        y_hat = self.decode(s_next)
        pred_pos = tensor_to_pos(y_hat.squeeze(0))
        return pred_pos

    def apply_tier1_realiasing(self, action_char: str, new_code_idx: int) -> None:
        """Tier 1 Revision: Re-map symbolic action to an existing codebook index."""
        self.mapping[action_char] = int(new_code_idx)
        if action_char in self.macro_mapping:
            del self.macro_mapping[action_char]
        if action_char in self.action_embeddings:
            del self.action_embeddings[action_char]

    def apply_tier2_macro(self, action_char: str, k1: int, k2: int) -> None:
        """Tier 2 Revision: Re-define symbolic action as a length-2 macro composition."""
        self.macro_mapping[action_char] = (int(k1), int(k2))
        if action_char in self.action_embeddings:
            del self.action_embeddings[action_char]

    def apply_tier3_prototype(self, action_char: str, new_prototype: torch.Tensor) -> None:
        """Tier 3 Revision: Slot a newly induced 16-dimensional continuous prototype for action."""
        emb = new_prototype.detach().clone().to(self.device)
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        self.action_embeddings[action_char] = emb
        if action_char in self.macro_mapping:
            del self.macro_mapping[action_char]
