"""
Baseline Architectures for OTIB-GridWorld:
1. Discrete Monolithic (Disc-Mono)
2. Continuous Monolithic (Cont-Mono)
3. Continuous Monolithic with Program Optimization (Cont-Mono-Opt)
Implements Section 5.2 and Appendix C.1 from Baek et al. (ICML 2026).
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .state_vae import StateVAE
from .codebook import VectorQuantizer
from .networks import TheoryProgrammer, ProgramExecutor


class DiscreteMonolithic(nn.Module):
    """
    Discrete Monolithic (Disc-Mono).
    Single-step conditional VQ-VAE with codebook size |E| = 36.
    """
    def __init__(
        self,
        state_vae: StateVAE,
        state_dim: int = 32,
        action_dim: int = 16,
        hidden_dim: int = 32,
        ff_dim: int = 128,
        codebook_size: int = 36,
        commitment_cost: float = 0.25
    ):
        super().__init__()
        self.state_vae = state_vae
        self.codebook_size = codebook_size
        self.programmer = TheoryProgrammer(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            ff_dim=ff_dim,
            num_primitives=codebook_size
        )
        self.codebook = VectorQuantizer(
            num_embeddings=codebook_size,
            embedding_dim=action_dim,
            commitment_cost=commitment_cost
        )
        self.executor = ProgramExecutor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            ff_dim=ff_dim
        )

    def forward_train(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        temperature: float = 0.3
    ) -> Dict[str, torch.Tensor]:
        s_x = self.state_vae.encode(x, deterministic=True)
        s_y = self.state_vae.encode(y, deterministic=True)
        logits = self.programmer(s_x, s_y)
        z, indices, vq_loss = self.codebook.forward_from_logits(logits, temperature=temperature, hard=True)
        s_next = self.executor(s_x, z)
        y_hat = self.state_vae.decode(s_next)
        B = y.size(0)
        target_idx = torch.argmax(y.view(B, -1), dim=-1)
        rec_flat = y_hat.view(B, -1)
        prob_target = rec_flat[torch.arange(B, device=y.device), target_idx]
        rec_loss = torch.mean(-torch.log(prob_target + 1e-7))
        total_loss = rec_loss + vq_loss
        return {
            'loss': total_loss,
            'rec_loss': rec_loss,
            'vq_loss': vq_loss,
            'y_hat': y_hat,
            'indices': indices
        }

    def evaluate_transfer(
        self,
        xs: torch.Tensor,
        ys: torch.Tensor,
        xq: torch.Tensor,
        yq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_xs = self.state_vae.encode(xs, deterministic=True)
        s_ys = self.state_vae.encode(ys, deterministic=True)
        logits = self.programmer(s_xs, s_ys)
        z, _ = self.codebook.greedy_from_logits(logits)

        # Support prediction
        s_ys_hat = self.executor(s_xs, z)
        y_hat_s = self.state_vae.decode(s_ys_hat)

        # Query prediction
        s_xq = self.state_vae.encode(xq, deterministic=True)
        s_yq_hat = self.executor(s_xq, z)
        y_hat_q = self.state_vae.decode(s_yq_hat)

        B = xs.shape[0]
        self_correct = torch.zeros(B, dtype=torch.bool, device=xs.device)
        transf_correct = torch.zeros(B, dtype=torch.bool, device=xs.device)

        for b in range(B):
            pred_s = (torch.argmax(y_hat_s[b]).item() // 10, torch.argmax(y_hat_s[b]).item() % 10)
            gt_s = (torch.argmax(ys[b]).item() // 10, torch.argmax(ys[b]).item() % 10)
            self_correct[b] = (pred_s == gt_s)

            pred_q = (torch.argmax(y_hat_q[b]).item() // 10, torch.argmax(y_hat_q[b]).item() % 10)
            gt_q = (torch.argmax(yq[b]).item() // 10, torch.argmax(yq[b]).item() % 10)
            transf_correct[b] = (pred_q == gt_q)

        return self_correct, transf_correct


class ContinuousMonolithic(nn.Module):
    """
    Continuous Monolithic (Cont-Mono).
    Single-step continuous conditional beta-VAE with z in R^16.
    """
    def __init__(
        self,
        state_vae: StateVAE,
        state_dim: int = 32,
        action_dim: int = 16,
        hidden_dim: int = 32,
        ff_dim: int = 128,
        beta: float = 0.01
    ):
        super().__init__()
        self.state_vae = state_vae
        self.action_dim = action_dim
        self.beta = beta

        self.encoder = nn.Sequential(
            nn.Linear(state_dim * 2, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, hidden_dim * 2)
        )
        self.fc_mu = nn.Linear(hidden_dim * 2, action_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, action_dim)

        self.executor = ProgramExecutor(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            ff_dim=ff_dim
        )

    def encode_action(self, s_x: torch.Tensor, s_y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cat_s = torch.cat([s_x, s_y], dim=-1)
        h = self.encoder(cat_s)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar

    def forward_train(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        s_x = self.state_vae.encode(x, deterministic=True)
        s_y = self.state_vae.encode(y, deterministic=True)
        z, mu, logvar = self.encode_action(s_x, s_y)
        s_next = self.executor(s_x, z)
        y_hat = self.state_vae.decode(s_next)

        B = y.size(0)
        target_idx = torch.argmax(y.view(B, -1), dim=-1)
        rec_flat = y_hat.view(B, -1)
        prob_target = rec_flat[torch.arange(B, device=y.device), target_idx]
        rec_loss = torch.mean(-torch.log(prob_target + 1e-7))

        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total_loss = rec_loss + self.beta * kl_loss
        return {
            'loss': total_loss,
            'rec_loss': rec_loss,
            'kl_loss': kl_loss,
            'y_hat': y_hat
        }

    def evaluate_transfer(
        self,
        xs: torch.Tensor,
        ys: torch.Tensor,
        xq: torch.Tensor,
        yq: torch.Tensor,
        optimize_test_time: bool = False,
        opt_steps: int = 5,
        opt_lr: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Supports both Cont-Mono (amortized) and Cont-Mono-Opt (gradient test-time optimization).
        """
        s_xs = self.state_vae.encode(xs, deterministic=True)
        s_ys = self.state_vae.encode(ys, deterministic=True)
        _, mu, _ = self.encode_action(s_xs, s_ys)

        z = mu.clone()
        if optimize_test_time:
            z = z.detach().requires_grad_(True)
            optimizer = torch.optim.Adam([z], lr=opt_lr)
            B = ys.size(0)
            target_idx = torch.argmax(ys.view(B, -1), dim=-1)
            with torch.enable_grad():
                for _ in range(opt_steps):
                    optimizer.zero_grad()
                    s_pred = self.executor(s_xs, z)
                    y_pred = self.state_vae.decode(s_pred)
                    flat_pred = y_pred.view(B, -1)
                    prob_tgt = flat_pred[torch.arange(B, device=ys.device), target_idx]
                    loss = torch.mean(-torch.log(prob_tgt + 1e-7))
                    loss.backward()
                    optimizer.step()
            z = z.detach()

        # Support prediction
        s_ys_hat = self.executor(s_xs, z)
        y_hat_s = self.state_vae.decode(s_ys_hat)

        # Query prediction
        s_xq = self.state_vae.encode(xq, deterministic=True)
        s_yq_hat = self.executor(s_xq, z)
        y_hat_q = self.state_vae.decode(s_yq_hat)

        B = xs.shape[0]
        self_correct = torch.zeros(B, dtype=torch.bool, device=xs.device)
        transf_correct = torch.zeros(B, dtype=torch.bool, device=xs.device)

        for b in range(B):
            pred_s = (torch.argmax(y_hat_s[b]).item() // 10, torch.argmax(y_hat_s[b]).item() % 10)
            gt_s = (torch.argmax(ys[b]).item() // 10, torch.argmax(ys[b]).item() % 10)
            self_correct[b] = (pred_s == gt_s)

            pred_q = (torch.argmax(y_hat_q[b]).item() // 10, torch.argmax(y_hat_q[b]).item() % 10)
            gt_q = (torch.argmax(yq[b]).item() // 10, torch.argmax(yq[b]).item() % 10)
            transf_correct[b] = (pred_q == gt_q)

        return self_correct, transf_correct
