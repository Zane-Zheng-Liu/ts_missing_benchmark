"""PHAT core module (adapted from "PHAT: Modeling Period Heterogeneity for MTS Forecasting").

This is a clean, trainable realization of PHAT's defining components: period folding,
the Positive-Negative X-shape Attention (PNA) with period-distance modulation, and a
frequency-agnostic forecasting head. Variates are processed channel-independently around a
single configurable dominant period, instead of the paper's data-dependent multi-bucket
grouping (which is incompatible with fixed-parameter batched training).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _RevIN(nn.Module):
    """Reversible instance normalization over the time dimension."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        self._mean = x.mean(dim=1, keepdim=True).detach()
        self._std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self._mean) / self._std
        return x * self.weight + self.bias

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.bias) / self.weight
        return x * self._std + self._mean


def _period_distance_masks(period: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (period, period, period) masks used by the positive/negative modulation terms."""
    idx = torch.arange(period)
    diff = (idx[:, None] - idx[None, :]) % period
    dist = torch.minimum(diff, period - diff).float()  # δ[m, s]
    d_ms = dist[:, None, :]  # [m, 1, s]
    d_mn = dist[:, :, None]  # [m, n, 1]
    eye = torch.eye(period).bool()[:, None, :]  # s == m
    mask_lt = ((d_ms < d_mn) | eye).float()
    mask_gt = ((d_ms > d_mn) | eye).float()
    return mask_lt, mask_gt


class _PNALayer(nn.Module):
    """Positive-Negative X-shape Attention over a folded (phase, offset) period grid."""

    def __init__(self, d_model: int, period: int, dropout: float) -> None:
        super().__init__()
        self.scale = d_model ** -0.5
        self.q_pos = nn.Linear(d_model, d_model)
        self.k_pos = nn.Linear(d_model, d_model)
        self.q_neg = nn.Linear(d_model, d_model)
        self.k_neg = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, 1)
        self.q_align = nn.Linear(d_model, d_model)
        self.k_align = nn.Linear(d_model, d_model)
        self.v_align = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        mask_lt, mask_gt = _period_distance_masks(period)
        self.register_buffer("mask_lt", mask_lt)
        self.register_buffer("mask_gt", mask_gt)

    def _period_offset_attention(self, z: torch.Tensor) -> torch.Tensor:
        # z: (rows, phase, offset, d) -> attend along the phase axis per offset column
        rows, phase, offset, d = z.shape
        zt = z.permute(0, 2, 1, 3).reshape(rows * offset, phase, d)

        pos = torch.matmul(self.q_pos(zt), self.k_pos(zt).transpose(-1, -2)) * self.scale
        neg = torch.matmul(self.q_neg(zt), self.k_neg(zt).transpose(-1, -2)) * self.scale
        pos = pos - torch.einsum("mns,bms->bmn", self.mask_lt, F.softplus(pos))
        neg = neg - torch.einsum("mns,bms->bmn", self.mask_gt, F.softplus(neg))

        gate = torch.sigmoid(self.gate(zt))  # (rows*offset, phase, 1)
        attn = torch.softmax(pos, dim=-1) - gate * torch.softmax(neg, dim=-1)
        out = torch.matmul(attn, self.value(zt))
        return out.reshape(rows, offset, phase, d).permute(0, 2, 1, 3)

    def _period_aligned_attention(self, z: torch.Tensor) -> torch.Tensor:
        # z: (rows, phase, offset, d) -> attend along the offset axis per phase row
        rows, phase, offset, d = z.shape
        zt = z.reshape(rows * phase, offset, d)
        attn = torch.softmax(
            torch.matmul(self.q_align(zt), self.k_align(zt).transpose(-1, -2)) * self.scale,
            dim=-1,
        )
        out = torch.matmul(attn, self.v_align(zt))
        return out.reshape(rows, phase, offset, d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        attended = self._period_aligned_attention(self._period_offset_attention(z))
        z = self.norm1(z + self.proj(attended))
        return self.norm2(z + self.ffn(z))


class PHATModel(nn.Module):
    """Period Heterogeneity-Aware Transformer for multivariate forecasting."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        period: int = 24,
        d_model: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.period = period
        self.n_periods = math.ceil(seq_len / period)
        self.padded_len = self.period * self.n_periods
        self.pad_len = self.padded_len - seq_len

        self.revin = _RevIN(enc_in)
        self.embed = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(period, self.n_periods, d_model))
        self.layers = nn.ModuleList(
            _PNALayer(d_model, period, dropout) for _ in range(n_layers)
        )
        self.unembed = nn.Linear(d_model, 1)
        self.head = nn.Linear(self.padded_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, enc_in)
        batch_size = x.shape[0]
        x = self.revin.normalize(x)

        series = x.permute(0, 2, 1).reshape(batch_size * self.enc_in, self.seq_len)
        if self.pad_len > 0:
            series = F.pad(series, (0, self.pad_len), mode="replicate")

        # fold into (rows=batch*channels, phase=period, offset=n_periods)
        grid = series.reshape(-1, self.n_periods, self.period).transpose(1, 2)
        z = self.embed(grid.unsqueeze(-1)) + self.pos_embedding
        for layer in self.layers:
            z = layer(z)

        # unfold back to time domain and forecast
        flat = self.unembed(z).squeeze(-1).transpose(1, 2).reshape(-1, self.padded_len)
        out = self.head(flat)
        out = out.reshape(batch_size, self.enc_in, self.pred_len).permute(0, 2, 1)
        return self.revin.denormalize(out)
