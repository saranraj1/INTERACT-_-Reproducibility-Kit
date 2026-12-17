"""
Trainer module for NEO and baselines.
Implements Two-Timescale Learning Rate, Cosine Annealing, Gumbel-Softmax Temperature Annealing,
and full training iteration loop.
"""

from typing import Dict, Optional
import math
import torch
from torch.utils.data import DataLoader

from ..models.neo import NeuralTheorizer
from ..models.state_vae import StateVAE
from .losses import compute_grid_cross_entropy, compute_neo_total_loss


def pretrain_state_vae(
    state_vae: StateVAE,
    dataloader: Optional[DataLoader] = None,
    num_epochs: int = 80,
    lr: float = 5e-3,
    device: str = "cpu",
    grid_size: int = 10,
) -> None:
    """
    Pretrain State VAE on canonical grid states (and optional dataloader batches) using log-space cross-entropy.
    """
    state_vae.to(device)
    optimizer = torch.optim.AdamW(state_vae.parameters(), lr=lr, weight_decay=1e-2)
    state_vae.train()

    # Canonical grid states
    from ..data.gridworld import pos_to_tensor
    canonical_x = [pos_to_tensor(r, c, grid_size=grid_size) for r in range(grid_size) for c in range(grid_size)]
    canonical_x = torch.stack(canonical_x, dim=0).to(device)
    n_cells = canonical_x.size(0)
    target_idx = torch.argmax(canonical_x.view(n_cells, -1), dim=-1)

    print(f"Pretraining State VAE for {num_epochs} epochs on grid state manifold...")
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        z, mu, logvar = state_vae.encoder(canonical_x)
        # Decode sampled posterior z so both mu and logvar align with StateVAE.forward
        if hasattr(state_vae, "decode_logits"):
            rec_logits = state_vae.decode_logits(z)
            rec_loss = compute_grid_cross_entropy(rec_logits, canonical_x, is_logits=True, reduction="mean")
            rec_flat = rec_logits.view(n_cells, -1)
        else:
            rec = state_vae.decode(z)
            rec_loss = compute_grid_cross_entropy(rec, canonical_x, is_logits=False, reduction="mean")
            rec_flat = rec.view(n_cells, -1)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = rec_loss + state_vae.beta * kl_loss
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 15 == 0 or epoch == num_epochs - 1:
            pred_idx = torch.argmax(rec_flat, dim=-1)
            acc = (pred_idx == target_idx).float().mean().item()
            print(f"  VAE Epoch {epoch+1:02d}/{num_epochs:02d} - NLL: {rec_loss.item():.4f}, State Accuracy: {acc*100:.1f}%")


class NEOTrainer:
    """
    Trainer for Neural Theorizer (NEO).
    """
    def __init__(
        self,
        model: NeuralTheorizer,
        lr: float = 5e-4,
        policy_lr_scale: float = 0.25,
        transition_lr_scale: float = 1.0,
        weight_decay: float = 1e-2,
        tau_start: float = 0.3,
        tau_end: float = 0.1,
        lambda_rec: float = 1.0,
        lambda_vq: float = 1.0,
        lambda_grounding: float = 0.1,
        warmup_ratio: float = 0.1,
        min_lr_ratio: float = 0.1,
        device: str = "cpu"
    ):
        self.model = model.to(device)
        self.device = device
        self.tau_start = tau_start
        self.tau_end = tau_end
        self.lambda_rec = lambda_rec
        self.lambda_vq = lambda_vq
        self.lambda_grounding = lambda_grounding
        self.warmup_ratio = warmup_ratio
        self.min_lr_ratio = min_lr_ratio

        # Two-timescale parameter grouping
        policy_params = list(self.model.programmer.parameters())
        transition_params = list(self.model.executor.parameters()) + list(self.model.codebook.parameters())

        self.optimizer = torch.optim.AdamW([
            {'params': policy_params, 'lr': lr * policy_lr_scale},
            {'params': transition_params, 'lr': lr * transition_lr_scale}
        ], weight_decay=weight_decay)

        self.base_lr = lr
        self.policy_lr_scale = policy_lr_scale
        self.transition_lr_scale = transition_lr_scale

    def get_temperature(self, current_step: int, total_steps: int) -> float:
        """Linear annealing of Gumbel-Softmax temperature tau."""
        progress = min(1.0, current_step / max(1, total_steps))
        return self.tau_start + progress * (self.tau_end - self.tau_start)

    def adjust_lr(self, current_step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1):
        """Cosine annealing with linear warmup."""
        if current_step < warmup_steps:
            lr_factor = float(current_step) / float(max(1, warmup_steps))
        else:
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_factor = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        self.optimizer.param_groups[0]['lr'] = self.base_lr * self.policy_lr_scale * lr_factor
        self.optimizer.param_groups[1]['lr'] = self.base_lr * self.transition_lr_scale * lr_factor

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int,
        total_epochs: int,
        K: int = 4
    ) -> Dict[str, float]:
        self.model.train()
        # Freeze State VAE
        self.model.state_vae.eval()
        for p in self.model.state_vae.parameters():
            p.requires_grad = False

        total_loss = 0.0
        total_rec_loss = 0.0
        total_vq_loss = 0.0
        total_grounding_loss = 0.0
        batches = 0

        total_steps = len(dataloader) * total_epochs
        warmup_steps = int(self.warmup_ratio * total_steps)
        temperature = self.tau_start

        for step, batch in enumerate(dataloader):
            global_step = epoch * len(dataloader) + step
            self.adjust_lr(global_step, total_steps, warmup_steps, min_ratio=self.min_lr_ratio)
            temperature = self.get_temperature(global_step, total_steps)

            x = batch['x'].to(self.device)
            y = batch['y'].to(self.device)

            self.optimizer.zero_grad()
            out = self.model.forward_train(x, y, K=K, temperature=temperature)
            best_logits = out.get('best_recon_logits')
            recon_input = best_logits if best_logits is not None else out['best_recon']

            loss, rec_l, vq_l, ground_l = compute_neo_total_loss(
                recon_y=recon_input,
                target_y=y,
                vq_loss=out['vq_loss'],
                states=out['states'],
                state_vae=self.model.state_vae,
                lambda_rec=self.lambda_rec,
                lambda_vq=self.lambda_vq,
                lambda_grounding=self.lambda_grounding,
                is_logits=(best_logits is not None),
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            total_rec_loss += rec_l.item()
            total_vq_loss += vq_l.item()
            total_grounding_loss += ground_l.item()
            batches += 1

        return {
            'loss': total_loss / max(1, batches),
            'rec_loss': total_rec_loss / max(1, batches),
            'vq_loss': total_vq_loss / max(1, batches),
            'grounding_loss': total_grounding_loss / max(1, batches),
            'temperature': temperature
        }
