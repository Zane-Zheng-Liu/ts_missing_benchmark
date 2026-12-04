"""VPNet core module (adapted from https://github.com/iuaku/VPNet, ICLR 2026)."""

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


class _PatchEncoder(nn.Module):
    """Shared overcomplete patch encoder: R^p -> R^H (H > p)."""

    def __init__(self, patch_len: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(patch_len, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.norm = nn.LayerNorm(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x))


class _PatchDecoder(nn.Module):
    """Shared patch decoder: R^H -> R^p."""

    def __init__(self, patch_len: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, patch_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _VarTCNBlock(nn.Module):
    """Depthwise 2D conv over the variate-patch field + pointwise inverted-bottleneck FFN."""

    def __init__(
        self,
        latent_dim: int,
        kernel_var: int,
        kernel_patch: int,
        ff_ratio: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (kernel_var // 2, kernel_patch // 2)
        self.dwconv = nn.Conv2d(
            latent_dim,
            latent_dim,
            kernel_size=(kernel_var, kernel_patch),
            padding=padding,
            groups=latent_dim,
        )
        self.bn = nn.BatchNorm2d(latent_dim)
        hidden = latent_dim * ff_ratio
        self.ffn = nn.Sequential(
            nn.Conv2d(latent_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(hidden, latent_dim, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (batch, latent_dim, variates, patches)
        y = F.gelu(self.bn(self.dwconv(z)))
        return z + self.ffn(y)


class VPNetModel(nn.Module):
    """VPNet: local cross-variate forecasting on a variate-patch field."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        patch_len: int = 16,
        latent_dim: int = 128,
        n_blocks: int = 2,
        kernel_var: int = 3,
        kernel_patch: int = 3,
        ff_ratio: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.patch_len = patch_len
        self.latent_dim = latent_dim
        self.patch_num = math.ceil(seq_len / patch_len)
        self.pad_len = self.patch_num * patch_len - seq_len
        self.pred_patch_num = math.ceil(pred_len / patch_len)

        self.revin = _RevIN(enc_in)
        self.encoder = _PatchEncoder(patch_len, latent_dim)
        self.decoder = _PatchDecoder(patch_len, latent_dim)
        self.blocks = nn.ModuleList(
            _VarTCNBlock(latent_dim, kernel_var, kernel_patch, ff_ratio, dropout)
            for _ in range(n_blocks)
        )
        self.head = nn.Sequential(
            nn.Linear(self.patch_num * latent_dim, self.patch_num * latent_dim),
            nn.GELU(),
            nn.Linear(self.patch_num * latent_dim, self.pred_patch_num * latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, enc_in)
        batch_size = x.shape[0]
        x = self.revin.normalize(x)

        # patchify -> (batch, channels, patch_num, patch_len)
        x = x.permute(0, 2, 1)
        if self.pad_len > 0:
            x = F.pad(x, (0, self.pad_len), mode="replicate")
        x = x.reshape(batch_size, self.enc_in, self.patch_num, self.patch_len)

        # patch encoder -> E: (batch, channels, patch_num, latent_dim)
        e = self.encoder(x)

        # channelization -> VP-Field Z0: (batch, latent_dim, channels, patch_num)
        z = e.permute(0, 3, 1, 2)
        for block in self.blocks:
            z = block(z)

        # output projection: per-variate flattened history -> predicted patch embeddings
        z = z.permute(0, 2, 3, 1)  # (batch, channels, patch_num, latent_dim)
        flat = z.reshape(batch_size, self.enc_in, self.patch_num * self.latent_dim)
        pred = self.head(flat).reshape(
            batch_size, self.enc_in, self.pred_patch_num, self.latent_dim
        )

        # shared decoder back to time domain -> (batch, channels, pred_patch_num, patch_len)
        pred = self.decoder(pred)
        pred = pred.reshape(batch_size, self.enc_in, self.pred_patch_num * self.patch_len)
        pred = pred[:, :, : self.pred_len].permute(0, 2, 1)
        return self.revin.denormalize(pred)
