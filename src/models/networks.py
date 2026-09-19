"""
FiLM-MLP Neural Network architectures for Theory Programmer and Program Executor.
Implements the exact model specifications from Appendix F.1 (Table 13, 14, 15).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMBlock(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) Block.
    Modulates input features h with condition c: FiLM(h, c) = gamma(c) * h + beta(c).
    """
    def __init__(self, in_features: int, cond_features: int, hidden_features: int):
        super().__init__()
        self.fc_in = nn.Linear(in_features, hidden_features)
        self.fc_cond = nn.Linear(cond_features, hidden_features * 2)
        self.fc_out = nn.Linear(hidden_features, in_features)
        self.norm = nn.LayerNorm(in_features)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # Generate scale (gamma) and shift (beta) from condition c
        gamma_beta = self.fc_cond(c)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)

        # Modulate
        h_mod = self.fc_in(h)
        h_mod = h_mod * (1.0 + gamma) + beta
        h_mod = F.relu(h_mod)
        h_mod = self.fc_out(h_mod)

        # Residual connection and layer normalization
        return self.norm(h + h_mod)


class TheoryProgrammer(nn.Module):
    """
    Theory Programmer q_phi(z_k | s_k, s_y).
    Goal-conditioned policy network predicting primitive logits given current state and target state.
    """
    def __init__(
        self,
        state_dim: int = 32,
        hidden_dim: int = 32,
        ff_dim: int = 128,
        num_primitives: int = 6
    ):
        super().__init__()
        self.state_embed = nn.Sequential(
            nn.Linear(state_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, hidden_dim)
        )
        self.target_embed = nn.Sequential(
            nn.Linear(state_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, hidden_dim)
        )
        self.film1 = FiLMBlock(in_features=hidden_dim, cond_features=hidden_dim, hidden_features=ff_dim)
        self.film2 = FiLMBlock(in_features=hidden_dim, cond_features=hidden_dim, hidden_features=ff_dim)
        self.fc_logits = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, num_primitives)
        )

    def forward(self, s_k: torch.Tensor, s_y: torch.Tensor) -> torch.Tensor:
        h_s = self.state_embed(s_k)
        h_y = self.target_embed(s_y)
        h = self.film1(h_s, h_y)
        h = self.film2(h, h_y)
        logits = self.fc_logits(h)
        return logits


class ProgramExecutor(nn.Module):
    """
    Shared Transition Model / Program Executor f_theta(s_k, z_k).
    Applies primitive operation z_k to state s_k to produce next state s_{k+1}.
    """
    def __init__(
        self,
        state_dim: int = 32,
        action_dim: int = 16,
        hidden_dim: int = 32,
        ff_dim: int = 128
    ):
        super().__init__()
        self.state_embed = nn.Sequential(
            nn.Linear(state_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, hidden_dim)
        )
        self.action_embed = nn.Sequential(
            nn.Linear(action_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, hidden_dim)
        )
        self.film1 = FiLMBlock(in_features=hidden_dim, cond_features=hidden_dim, hidden_features=ff_dim)
        self.film2 = FiLMBlock(in_features=hidden_dim, cond_features=hidden_dim, hidden_features=ff_dim)
        self.fc_out = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, state_dim)
        )

    def forward(self, s_k: torch.Tensor, z_k: torch.Tensor) -> torch.Tensor:
        h_s = self.state_embed(s_k)
        h_a = self.action_embed(z_k)
        h = self.film1(h_s, h_a)
        h = self.film2(h, h_a)
        delta_s = self.fc_out(h)
        # Residual state transition: s_{k+1} = s_k + delta_s
        return s_k + delta_s
