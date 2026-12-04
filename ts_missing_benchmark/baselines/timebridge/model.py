"""TimeBridge core module (adapted from https://github.com/Hank0626/TimeBridge)."""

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


class _MovingAvgDetrend(nn.Module):
    """Remove the moving-average trend across the patch-token sequence."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, tokens, d_model); average is taken along the token axis.
        tokens = x.shape[1]
        kernel = min(self.kernel_size, tokens)
        if kernel < 2:
            return x
        pad_left = (kernel - 1) // 2
        pad_right = kernel - 1 - pad_left
        padded = F.pad(x.transpose(1, 2), (pad_left, pad_right), mode="replicate")
        trend = F.avg_pool1d(padded, kernel_size=kernel, stride=1).transpose(1, 2)
        return x - trend


class _FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class _IntegratedBlock(nn.Module):
    """Intra-variate attention that removes short-term non-stationarity."""

    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float, kernel_size: int) -> None:
        super().__init__()
        self.detrend = _MovingAvgDetrend(kernel_size)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = _FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query = self.detrend(x)
        attended, _ = self.attn(query, query, x)
        x = self.norm(x + attended)
        return self.ffn(x)


class _CointegratedBlock(nn.Module):
    """Inter-variate attention that preserves long-term non-stationarity."""

    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = _FeedForward(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attn(x, x, x)
        x = self.norm(x + attended)
        return self.ffn(x)


class TimeBridgeModel(nn.Module):
    """TimeBridge forecaster bridging short-term and long-term non-stationarity."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        patch_len: int = 16,
        d_model: int = 128,
        d_ff: int = 256,
        n_heads: int = 8,
        e_layers: int = 2,
        c_layers: int = 1,
        down_patches: int | None = None,
        dropout: float = 0.1,
        moving_avg: int = 25,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.patch_len = patch_len
        self.patch_num = math.ceil(seq_len / patch_len)
        self.pad_len = self.patch_num * patch_len - seq_len
        self.down_patches = down_patches or max(1, self.patch_num // 2)

        self.revin = _RevIN(enc_in)
        self.embed = nn.Linear(patch_len, d_model)
        self.integrated = nn.ModuleList(
            _IntegratedBlock(d_model, d_ff, n_heads, dropout, moving_avg)
            for _ in range(e_layers)
        )
        self.downsample = nn.Linear(self.patch_num, self.down_patches)
        self.down_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cointegrated = nn.ModuleList(
            _CointegratedBlock(d_model, d_ff, n_heads, dropout)
            for _ in range(c_layers)
        )
        self.head = nn.Linear(self.down_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, enc_in)
        batch_size = x.shape[0]
        x = self.revin.normalize(x)

        # patch embedding -> (batch, channels, patch_num, d_model)
        x = x.permute(0, 2, 1)
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode="replicate")
        x = x.reshape(batch_size, self.enc_in, self.patch_num, self.patch_len)
        tokens = self.embed(x)

        # integrated attention (channel-independent, over patch tokens)
        d_model = tokens.shape[-1]
        tokens = tokens.reshape(batch_size * self.enc_in, self.patch_num, d_model)
        for block in self.integrated:
            tokens = block(tokens)

        # patch downsampling: fewer, information-richer patches
        query = self.downsample(tokens.transpose(1, 2)).transpose(1, 2)
        tokens, _ = self.down_attn(query, tokens, tokens)

        # cointegrated attention (channel-dependent, over variates per position)
        tokens = tokens.reshape(batch_size, self.enc_in, self.down_patches, d_model)
        tokens = tokens.permute(0, 2, 1, 3).reshape(
            batch_size * self.down_patches, self.enc_in, d_model
        )
        for block in self.cointegrated:
            tokens = block(tokens)
        tokens = tokens.reshape(batch_size, self.down_patches, self.enc_in, d_model)
        tokens = tokens.permute(0, 2, 1, 3)

        # prediction head + denormalize
        flat = tokens.reshape(batch_size, self.enc_in, self.down_patches * d_model)
        out = self.head(flat).permute(0, 2, 1)
        return self.revin.denormalize(out)
