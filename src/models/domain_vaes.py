"""
Perceptual StateVAE Variants for Extended Domains:
  1. ArithmeticStateVAE: 1D perceptual encoder-decoder over 100-bin blurred number-line densities.
  2. ArenaStateVAE: 2D CNN encoder-decoder over (1, 16, 16) continuous Gaussian-blob frames.

Both expose `.encoder()`, `.decoder()`, `.encode()`, `.decode_logits()`, `.decode()`, `.state_dim`,
and `.beta` so unmodified NeuralTheorizer (FiLM-MLP Programmer + Executor + VectorQuantizer) runs directly.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ArithmeticEncoder(nn.Module):
    def __init__(self, num_states: int = 100, state_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_states, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, state_dim)
        self.fc_logvar = nn.Linear(128, state_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)
        h = self.net(x.view(B, -1))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return z, mu, logvar


class _ArithmeticDecoder(nn.Module):
    def __init__(self, state_dim: int = 32, num_states: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_states),
        )

    def forward_logits(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).unsqueeze(1)  # (B, 1, num_states) matching (B, C, ...) contract

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(s), dim=-1)


class ArithmeticStateVAE(nn.Module):
    def __init__(self, num_states: int = 100, state_dim: int = 32, beta: float = 1e-5):
        super().__init__()
        self.num_states = num_states
        self.state_dim = state_dim
        self.beta = beta
        self.encoder = _ArithmeticEncoder(num_states=num_states, state_dim=state_dim)
        self.decoder = _ArithmeticDecoder(state_dim=state_dim, num_states=num_states)

    def encode(self, x: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        z, mu, _ = self.encoder(x)
        return mu if deterministic else z

    def decode_logits(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder.forward_logits(s)

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder(s)

    def forward(self, x: torch.Tensor):
        z, mu, logvar = self.encoder(x)
        return self.decoder(z), mu, logvar, z


class _Coord1DEncoder(nn.Module):
    """Parameter-free pixel-expectation 1D coordinate encoder mapping 100-bin densities into R^state_dim."""

    def __init__(self, num_states: int = 100, state_dim: int = 32, scale: float = 12.0):
        super().__init__()
        self.num_states = num_states
        self.mid = (num_states - 1) / 2.0
        self.register_buffer("coords", torch.arange(num_states, dtype=torch.float32).view(1, num_states))
        gen = torch.Generator().manual_seed(0)
        q, _ = torch.linalg.qr(torch.randn(state_dim, 1, generator=gen))
        self.register_buffer("proj", q.t() * scale)  # (1, state_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)
        probs = x.view(B, -1)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        e_n = (probs * self.coords).sum(dim=-1, keepdim=True)
        centered = (e_n - self.mid) / self.mid
        mu = centered @ self.proj
        return mu, mu, torch.zeros_like(mu)


class _LargeArithmeticDecoder(nn.Module):
    def __init__(self, state_dim: int = 32, num_states: int = 100):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_states),
        )

    def forward_logits(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s).unsqueeze(1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward_logits(s), dim=-1)


class EquivLinearArithmeticVAE(nn.Module):
    """Exact 1D analogue of EquivariantLinearStateVAE for perceptual number-line densities."""

    def __init__(self, num_states: int = 100, state_dim: int = 32, beta: float = 1e-5, scale: float = 12.0):
        super().__init__()
        self.num_states = num_states
        self.state_dim = state_dim
        self.beta = beta
        self.encoder = _Coord1DEncoder(num_states=num_states, state_dim=state_dim, scale=scale)
        self.decoder = _LargeArithmeticDecoder(state_dim=state_dim, num_states=num_states)

    def encode(self, x: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        _, mu, _ = self.encoder(x)
        return mu

    def decode_logits(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder.forward_logits(s)

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder(s)

    def forward(self, x: torch.Tensor):
        mu, _, logvar = self.encoder(x)
        return self.decoder(mu), mu, logvar, mu


class _ArenaEncoder(nn.Module):
    def __init__(self, grid_size: int = 16, state_dim: int = 32):
        super().__init__()
        half = grid_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * half * half, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, state_dim)
        self.fc_logvar = nn.Linear(128, state_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        h = self.fc(h.view(h.size(0), -1))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        return z, mu, logvar


class _ArenaDecoder(nn.Module):
    def __init__(self, grid_size: int = 16, state_dim: int = 32):
        super().__init__()
        self.half = grid_size // 2
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * self.half * self.half),
            nn.ReLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 8x8 -> 16x16
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

    def forward_logits(self, s: torch.Tensor) -> torch.Tensor:
        h = self.fc(s).view(s.size(0), 64, self.half, self.half)
        return self.deconv(h)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(s)
        B, C, H, W = logits.shape
        return F.softmax(logits.view(B, C, -1), dim=-1).view(B, C, H, W)


class ArenaStateVAE(nn.Module):
    def __init__(self, grid_size: int = 16, state_dim: int = 32, beta: float = 1e-5):
        super().__init__()
        self.grid_size = grid_size
        self.state_dim = state_dim
        self.beta = beta
        self.encoder = _ArenaEncoder(grid_size=grid_size, state_dim=state_dim)
        self.decoder = _ArenaDecoder(grid_size=grid_size, state_dim=state_dim)

    def encode(self, x: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        z, mu, _ = self.encoder(x)
        return mu if deterministic else z

    def decode_logits(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder.forward_logits(s)

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder(s)

    def forward(self, x: torch.Tensor):
        z, mu, logvar = self.encoder(x)
        return self.decoder(z), mu, logvar, z
