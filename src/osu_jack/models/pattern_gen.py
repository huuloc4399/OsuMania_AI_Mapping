"""Model 2: Autoregressive Transformer Decoder for 4K Jack column patterns."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

POPCOUNT_LUT = np.array([i.bit_count() for i in range(16)], dtype=np.int64)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding up to max_len."""

    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class PatternGeneratorNet(nn.Module):
    """Autoregressive causal Transformer predicting 16-state 4K patterns per note event."""

    def __init__(
        self,
        vocab_size: int = 16,
        in_channels: int = 4,
        n_mels: int = 80,
        audio_window: int = 3,
        cond_dim: int = 3,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.15,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        if n_mels % 16 != 0:
            raise ValueError(f"n_mels must be divisible by 16, got {n_mels}")
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.audio_cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(4, 1)),
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=(4, 1)),
        )
        freq_out = n_mels // 16
        self.audio_proj = nn.Linear(64 * freq_out * audio_window, d_model)

        self.state_emb = nn.Embedding(vocab_size, d_model)
        self.density_emb = nn.Embedding(5, 64)
        self.dt_proj = nn.Sequential(nn.Linear(1, 32), nn.GELU())
        self.cond_proj = nn.Sequential(nn.Linear(cond_dim, 64), nn.GELU())

        self.fuse = nn.Sequential(
            nn.Linear(d_model + d_model + 64 + 32 + 64, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_seq_len)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        audio_win: torch.Tensor,
        prev_state: torch.Tensor,
        density: torch.Tensor,
        delta_t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass over note-event sequences.

        Args:
            audio_win: (B, L, 4, n_mels, audio_window)
            prev_state: (B, L) int64
            density: (B, L) int64 in {1..4}
            delta_t: (B, L) float32
            cond: (B, L, cond_dim) float32
        """
        bsz, seq_len, n_ch, n_mels, win = audio_win.shape
        a_flat = audio_win.reshape(bsz * seq_len, n_ch, n_mels, win)
        a_feat = self.audio_cnn(a_flat).reshape(bsz, seq_len, -1)
        a_emb = self.audio_proj(a_feat)

        s_emb = self.state_emb(prev_state)
        d_emb = self.density_emb(density)
        dt_emb = self.dt_proj(delta_t.unsqueeze(-1))
        c_emb = self.cond_proj(cond)

        x = self.fuse(torch.cat([a_emb, s_emb, d_emb, dt_emb, c_emb], dim=-1))
        x = self.pos_enc(x)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        h = self.transformer(x, mask=causal_mask, is_causal=True)
        return self.head(self.norm_out(h))

    @torch.no_grad()
    def generate(
        self,
        audio_win: torch.Tensor,
        density: torch.Tensor,
        delta_t: torch.Tensor,
        cond: torch.Tensor,
        temperature: float = 0.55,
        top_k: int = 3,
        chordjack_bias: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Autoregressively decodes 4-bit states constrained to target chord density.

        Args:
            audio_win: (N_ev, 4, n_mels, audio_window)
            density: (N_ev,) int64 in {1..4}
            delta_t: (N_ev,) float32
            cond: (N_ev, 3) float32
            chordjack_bias: Optional scalar or (N_ev,) bonus encouraging chord overlap
                (chordjack) with the previous row during Kiai highlight sections.

        Returns:
            states: (N_ev,) int64 in {1..15}
            probs: (N_ev, 16) float32 density-masked probabilities per step
        """
        self.eval()
        device = next(self.parameters()).device
        n_ev = int(density.shape[0])
        if n_ev == 0:
            return np.zeros(0, dtype=np.int64), np.zeros((0, self.vocab_size), dtype=np.float32)

        states = np.zeros(n_ev, dtype=np.int64)
        all_probs = np.zeros((n_ev, self.vocab_size), dtype=np.float32)
        popcount_t = torch.from_numpy(POPCOUNT_LUT).to(device)
        state_idx_t = torch.arange(self.vocab_size, device=device, dtype=torch.long)

        ctx_max = min(self.max_seq_len, 256)
        for idx in range(n_ev):
            d_target = int(density[idx].item()) if torch.is_tensor(density) else int(density[idx])
            if d_target == 4:
                states[idx] = 15
                all_probs[idx, 15] = 1.0
                continue

            win_start = max(0, idx - ctx_max + 1)
            cur_len = idx - win_start + 1

            prev_seq = np.zeros(cur_len, dtype=np.int64)
            if cur_len > 1:
                prev_seq[1:] = states[win_start:idx]

            a_ctx = audio_win[win_start : idx + 1].unsqueeze(0).to(device)
            p_ctx = torch.from_numpy(prev_seq).unsqueeze(0).to(device)
            d_ctx = density[win_start : idx + 1].unsqueeze(0).to(device)
            dt_ctx = delta_t[win_start : idx + 1].unsqueeze(0).to(device)
            c_ctx = cond[win_start : idx + 1].unsqueeze(0).to(device)

            logits = self.forward(a_ctx, p_ctx, d_ctx, dt_ctx, c_ctx)[0, -1]  # (16,)
            valid_states = popcount_t == d_target
            logits = logits.masked_fill(~valid_states, -1e9)

            # Encourage chordjack (overlapping column jacks on multi-note chords) when requested
            bias_val = (
                float(chordjack_bias[idx])
                if isinstance(chordjack_bias, np.ndarray)
                else float(chordjack_bias)
            )
            if bias_val > 0.0 and d_target >= 2 and idx > 0:
                prev_s = int(states[idx - 1])
                if prev_s > 0:
                    has_jack_overlap = (state_idx_t & prev_s) != 0
                    logits = logits + has_jack_overlap.to(logits.dtype) * bias_val

            probs_t = F.softmax(logits, dim=-1)
            all_probs[idx] = probs_t.cpu().numpy()

            if temperature <= 0.0:
                chosen = int(logits.argmax().item())
            else:
                scaled = logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(scaled, k=min(top_k, int(valid_states.sum().item())))
                    scaled = scaled.masked_fill(scaled < vals[-1], -1e9)
                sample_probs = F.softmax(scaled, dim=-1)
                chosen = int(torch.multinomial(sample_probs, num_samples=1).item())
            states[idx] = chosen

        return states, all_probs


def compute_pattern_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Computes masked cross-entropy loss over non-empty 4K states (1..15)."""
    valid_nonzero = valid_mask & (targets > 0)
    logits_flat = logits[valid_nonzero]
    targets_flat = targets[valid_nonzero]
    if targets_flat.numel() == 0:
        return logits.sum() * 0.0
    # Score strictly across valid non-empty states (1..15) so label smoothing has no -1e4 offset
    return F.cross_entropy(logits_flat[:, 1:], targets_flat - 1, label_smoothing=label_smoothing)
