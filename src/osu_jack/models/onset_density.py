"""Model 1: CNN + BiLSTM Onset & Density Detector for 4K Jack beatmaps."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class OnsetDensityNet(nn.Module):
    """Predicts 5-class note density {0:none, 1:single, 2:jump, 3:hand, 4:quad} per grid step."""

    def __init__(
        self,
        in_channels: int = 4,
        n_mels: int = 80,
        cond_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        if n_mels % 16 != 0:
            raise ValueError(f"n_mels must be divisible by 16, got {n_mels}")
        if hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim must be even for BiLSTM, got {hidden_dim}")

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(3, 5), padding=(1, 2)),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=(3, 5), padding=(1, 2)),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(4, 1)),
        )

        freq_out = n_mels // 16
        self.spec_proj = nn.Linear(128 * freq_out, hidden_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, 32),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm_seq = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, spec: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            spec: (B, 4, n_mels, T) float tensor.
            cond: (B, T, cond_dim) float tensor.

        Returns:
            logits: (B, T, num_classes)
        """
        feat = self.cnn(spec)  # (B, 128, freq_out, T)
        b, c, f, t = feat.shape
        feat = feat.reshape(b, c * f, t).transpose(1, 2)  # (B, T, 128 * freq_out)
        spec_emb = self.spec_proj(feat)
        cond_emb = self.cond_proj(cond)
        x = self.fuse(torch.cat([spec_emb, cond_emb], dim=-1))
        seq_out, _ = self.lstm(x)
        h = self.norm_seq(x + seq_out)
        return self.head(h)


class MaskedFocalLoss(nn.Module):
    """Multi-class Focal Loss with class weights, label smoothing, and padding mask."""

    def __init__(
        self,
        gamma: float = 1.5,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Computes masked focal loss over valid (non-padded) grid steps."""
        logits_flat = logits[valid_mask]
        targets_flat = targets[valid_mask]
        if targets_flat.numel() == 0:
            return logits.sum() * 0.0

        ce = F.cross_entropy(
            logits_flat,
            targets_flat,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        log_pt = -F.cross_entropy(logits_flat, targets_flat, reduction="none")
        pt = torch.exp(log_pt)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def compute_balanced_class_weights(
    class_counts: np.ndarray,
    max_weight: float = 8.0,
) -> torch.Tensor:
    """Computes inverse-sqrt class weights normalized around class 0 and clamped."""
    counts = np.maximum(class_counts.astype(np.float64), 1.0)
    inv_sqrt = np.sqrt(counts.sum() / counts)
    weights = inv_sqrt / inv_sqrt[0]
    weights = np.clip(weights, 0.5, max_weight)
    return torch.tensor(weights, dtype=torch.float32)
