"""
State Variational Autoencoder (VAE) for GridWorld.
Implements the CNN encoder-decoder architecture specified in Appendix F.1 (Table 12).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class StateEncoder(nn.Module):
    """
    CNN Encoder mapping 1x10x10 grid observation to latent state s in R^32.
    """
    def __init__(self, in_channels: int = 1, state_dim: int = 32, is_vae: bool = True):
        super().__init__()
        self.is_vae = is_vae
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 10x10 -> 5x5
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 5 * 5, 128),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(128, state_dim)
        if self.is_vae:
            self.fc_logvar = nn.Linear(128, state_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        h = self.fc(h)
        mu = self.fc_mu(h)
        if self.is_vae:
            logvar = self.fc_logvar(h)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            return z, mu, logvar
        else:
            return mu, mu, torch.zeros_like(mu)


class StateDecoder(nn.Module):
    """
    CNN Decoder mapping latent state s in R^32 back to 1x10x10 grid observation.
    """
    def __init__(self, state_dim: int = 32, out_channels: int = 1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 5 * 5),
            nn.ReLU()
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 5x5 -> 10x10
            nn.ReLU(),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1)
        )

    def forward_logits(self, s: torch.Tensor) -> torch.Tensor:
        """Decode latent state to unnormalized spatial logits (B, C, H, W)."""
        h = self.fc(s)
        h = h.view(h.size(0), 64, 5, 5)
        return self.deconv(h)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(s)
        # Normalize over spatial grid so each output is a valid probability map
        B, C, H, W = logits.shape
        flat_logits = logits.view(B, C, -1)
        probs = F.softmax(flat_logits, dim=-1).view(B, C, H, W)
        return probs


class StateVAE(nn.Module):
    """
    Full State VAE used as the shared observation foundation.
    """
    def __init__(self, state_dim: int = 32, beta: float = 1e-5):
        super().__init__()
        self.state_dim = state_dim
        self.beta = beta
        self.encoder = StateEncoder(in_channels=1, state_dim=state_dim, is_vae=True)
        self.decoder = StateDecoder(state_dim=state_dim, out_channels=1)

    def encode(self, x: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        z, mu, logvar = self.encoder(x)
        return mu if deterministic else z

    def decode(self, s: torch.Tensor) -> torch.Tensor:
        return self.decoder(s)

    def decode_logits(self, s: torch.Tensor) -> torch.Tensor:
        """Return unnormalized spatial decoder logits for numerically stable log-space NLL."""
        return self.decoder.forward_logits(s)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, mu, logvar = self.encoder(x)
        recon = self.decoder(z)
        # Loss computation
        recon_loss = F.mse_loss(recon, x)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = recon_loss + self.beta * kl_loss
        return recon, recon_loss, kl_loss, total_loss
