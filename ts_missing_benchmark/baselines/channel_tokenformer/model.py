"""ChannelTokenFormer core (ICLR 2026; adapted for sync + missing-mask forecasting).

Faithful components used here: channel tokens as attention anchors, patch tokens with
mask-guided dropping of fully unobserved patches, and cross-channel attention.
Frequency-based per-channel patch lengths are reduced to a shared patch_len for the
benchmark's synchronous CSVs.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # key_padding_mask: True marks positions to ignore
        attended, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ffn(x))


class ChannelTokenFormerModel(nn.Module):
    """Missing-aware ChannelTokenFormer for multivariate forecasting."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        patch_len: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        n_channel_tokens: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.patch_len = patch_len
        self.d_model = d_model
        self.n_channel_tokens = n_channel_tokens
        self.patch_num = math.ceil(seq_len / patch_len)
        self.pad_len = self.patch_num * patch_len - seq_len

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.channel_embed = nn.Embedding(enc_in, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_num, d_model))
        self.channel_tokens = nn.Parameter(torch.zeros(1, enc_in, n_channel_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.channel_tokens, std=0.02)

        self.layers = nn.ModuleList(
            _EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)
        )
        self.head = nn.Sequential(
            nn.Linear(n_channel_tokens * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, pred_len),
        )

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # values/mask: (batch, seq_len, enc_in); mask uses 1 for observed
        batch_size = values.shape[0]
        counts = mask.sum(dim=1).clamp(min=1.0)
        mean = (values * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        var = (((values - mean) ** 2) * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        std = torch.sqrt(var + 1e-5)
        x = ((values - mean) / std) * mask

        # (B, C, L) -> patches (B, C, P, patch_len)
        series = x.permute(0, 2, 1)
        series_mask = mask.permute(0, 2, 1)
        if self.pad_len > 0:
            series = F.pad(series, (0, self.pad_len))
            series_mask = F.pad(series_mask, (0, self.pad_len))
        patches = series.reshape(batch_size, self.enc_in, self.patch_num, self.patch_len)
        patch_obs = series_mask.reshape(batch_size, self.enc_in, self.patch_num, self.patch_len)
        valid_patch = patch_obs.sum(dim=-1) > 0  # (B, C, P)

        tokens = self.patch_embed(patches) + self.pos_embed
        ch = self.channel_embed(torch.arange(self.enc_in, device=values.device))
        tokens = tokens + ch.view(1, self.enc_in, 1, self.d_model)
        channel_tokens = self.channel_tokens.expand(batch_size, -1, -1, -1) + ch.view(
            1, self.enc_in, 1, self.d_model
        )

        # Flatten channel×token sequence: [channel tokens | patch tokens]
        seq = torch.cat([channel_tokens, tokens], dim=2)
        seq = seq.reshape(batch_size, self.enc_in * (self.n_channel_tokens + self.patch_num), self.d_model)
        channel_valid = torch.ones(
            batch_size, self.enc_in, self.n_channel_tokens, dtype=torch.bool, device=values.device
        )
        token_valid = torch.cat([channel_valid, valid_patch], dim=2)
        key_padding_mask = ~token_valid.reshape(batch_size, -1)

        for layer in self.layers:
            seq = layer(seq, key_padding_mask=key_padding_mask)

        seq = seq.reshape(batch_size, self.enc_in, self.n_channel_tokens + self.patch_num, self.d_model)
        channel_out = seq[:, :, : self.n_channel_tokens, :].reshape(batch_size, self.enc_in, -1)
        pred = self.head(channel_out).permute(0, 2, 1)
        return pred * std + mean
