"""SRSNet core module (adapted from https://github.com/decisionintelligence/SRSNet, NeurIPS 2025)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

_EPS = 1e-8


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


def _scorer_mlp(in_dim: int, out_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


def _hard_select_gradient(scores: torch.Tensor) -> torch.Tensor:
    """All-ones tensor carrying gradients back to `scores` (differentiable hard selection)."""
    safe = scores + _EPS
    return safe * (1.0 / safe).detach()


def _sinusoidal_position_embedding(num_positions: int, dim: int) -> torch.Tensor:
    position = torch.arange(num_positions).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(num_positions, dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


class SRSNetModel(nn.Module):
    """SRSNet: Selective Representation Space (Selective Patching + Dynamic Reassembly) + MLP head."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        scorer_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.patch_len = patch_len
        self.stride = stride

        self.num_patches = math.ceil((seq_len - patch_len) / stride) + 1
        self.padded_len = patch_len + (self.num_patches - 1) * stride
        self.pad_len = self.padded_len - seq_len
        self.num_candidates = (self.num_patches - 1) * stride + 1

        self.revin = _RevIN(enc_in)
        self.scorer_select = _scorer_mlp(patch_len, self.num_patches, scorer_hidden)
        self.scorer_reassembly = _scorer_mlp(patch_len, 1, scorer_hidden)
        self.embed_conventional = nn.Linear(patch_len, d_model)
        self.embed_selective = nn.Linear(patch_len, d_model)
        self.alpha = nn.Parameter(torch.zeros(self.num_patches, d_model))
        self.register_buffer(
            "position_embedding",
            _sinusoidal_position_embedding(self.num_patches, d_model),
        )
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def _selective_patching(self, candidates: torch.Tensor) -> torch.Tensor:
        # candidates: (rows, num_candidates, patch_len) -> selected (rows, num_patches, patch_len)
        scores = self.scorer_select(candidates)  # (rows, num_candidates, num_patches)
        best_scores, best_idx = scores.max(dim=1)  # (rows, num_patches)
        idx = best_idx.unsqueeze(-1).expand(-1, -1, self.patch_len)
        selected = torch.gather(candidates, 1, idx)
        return selected * _hard_select_gradient(best_scores).unsqueeze(-1)

    def _dynamic_reassembly(self, selected: torch.Tensor) -> torch.Tensor:
        # selected: (rows, num_patches, patch_len)
        scores = self.scorer_reassembly(selected).squeeze(-1)  # (rows, num_patches)
        order = torch.argsort(scores, dim=1)
        sorted_scores = torch.gather(scores, 1, order)
        idx = order.unsqueeze(-1).expand(-1, -1, self.patch_len)
        sorted_patches = torch.gather(selected, 1, idx)
        return sorted_patches * _hard_select_gradient(sorted_scores).unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, enc_in)
        batch_size = x.shape[0]
        x = self.revin.normalize(x)

        # channel-independent flattening -> (batch * channels, seq_len)
        series = x.permute(0, 2, 1).reshape(batch_size * self.enc_in, self.seq_len)
        if self.pad_len > 0:
            series = nn.functional.pad(series, (0, self.pad_len), mode="replicate")

        conventional = series.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        candidates = series.unfold(dimension=-1, size=self.patch_len, step=1)

        selected = self._selective_patching(candidates)
        reassembled = self._dynamic_reassembly(selected)

        # adaptive fusion of conventional and selective patch embeddings + position embedding
        emb_conventional = self.embed_conventional(conventional)
        emb_selective = self.embed_selective(reassembled)
        alpha = torch.sigmoid(self.alpha)
        embeddings = alpha * emb_conventional + (1.0 - alpha) * emb_selective
        embeddings = embeddings + self.position_embedding

        flat = embeddings.reshape(batch_size * self.enc_in, -1)
        out = self.head(flat)
        out = out.reshape(batch_size, self.enc_in, self.pred_len).permute(0, 2, 1)
        return self.revin.denormalize(out)
