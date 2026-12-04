"""MOSES core (ICLR 2026): mixture of separable flows, point-forecast mean."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attended, _ = self.attn(
            query, key, value, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = self.norm1(query + self.drop(attended))
        return self.norm2(x + self.drop(self.ff(x)))


class MOSESModel(nn.Module):
    """Missing-aware MOSES adapted for dense windows and MSE point forecasts."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 64,
        n_heads: int = 2,
        n_layers: int = 1,
        n_components: int = 3,
        max_points: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.d_model = d_model
        self.n_components = n_components
        self.max_points = max_points

        self.channel_embed = nn.Embedding(enc_in, d_model)
        self.time_mlp = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.value_mlp = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.obs_proj = nn.Linear(3 * d_model, d_model)
        self.qry_proj = nn.Linear(2 * d_model, d_model)

        self.obs_layers = nn.ModuleList(
            _AttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        )
        self.qry_layers = nn.ModuleList(
            _AttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        )

        self.mix_query = nn.Parameter(torch.randn(n_components, d_model) / math.sqrt(d_model))
        self.component_heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )
            for _ in range(n_components)
        )
        # Separable elementwise affine "flow" on mixture mean (shared across queries).
        self.flow_scale = nn.Parameter(torch.ones(n_components))
        self.flow_shift = nn.Parameter(torch.zeros(n_components))

    def _select_points(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, channels = values.shape
        device = values.device
        max_points = self.max_points
        time_grid = torch.linspace(0.0, 1.0, seq_len, device=device)

        out_times = values.new_zeros(batch_size, max_points)
        out_channels = torch.zeros(batch_size, max_points, dtype=torch.long, device=device)
        out_values = values.new_zeros(batch_size, max_points)
        out_valid = torch.zeros(batch_size, max_points, dtype=torch.bool, device=device)

        for batch_idx in range(batch_size):
            t_idx, c_idx = torch.nonzero(mask[batch_idx].bool(), as_tuple=True)
            if t_idx.numel() == 0:
                out_valid[batch_idx, 0] = True
                continue
            order = torch.argsort(t_idx * channels + c_idx)
            t_idx = t_idx[order]
            c_idx = c_idx[order]
            if t_idx.numel() > max_points:
                t_idx = t_idx[-max_points:]
                c_idx = c_idx[-max_points:]
            count = t_idx.numel()
            out_times[batch_idx, :count] = time_grid[t_idx]
            out_channels[batch_idx, :count] = c_idx
            out_values[batch_idx, :count] = values[batch_idx, t_idx, c_idx]
            out_valid[batch_idx, :count] = True
        return out_times, out_channels, out_values, out_valid

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = values.shape
        device = values.device

        counts = mask.sum(dim=1).clamp(min=1.0)
        mean = (values * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        var = (((values - mean) ** 2) * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        std = torch.sqrt(var + 1e-5)
        x = ((values - mean) / std) * mask

        times, channel_ids, point_values, valid = self._select_points(x, mask)
        pad_mask = ~valid

        obs = self.obs_proj(
            torch.cat(
                [
                    self.channel_embed(channel_ids),
                    self.time_mlp(times.unsqueeze(-1)),
                    self.value_mlp(point_values.unsqueeze(-1)),
                ],
                dim=-1,
            )
        )
        obs = obs * valid.unsqueeze(-1)
        for layer in self.obs_layers:
            obs = layer(obs, obs, obs, key_padding_mask=pad_mask)
            obs = obs * valid.unsqueeze(-1)

        future = torch.linspace(1.0, 1.0 + self.pred_len / max(seq_len, 1), self.pred_len, device=device)
        q_times = future.view(1, self.pred_len, 1).expand(batch_size, self.pred_len, channels)
        q_channels = (
            torch.arange(channels, device=device).view(1, 1, channels).expand(batch_size, self.pred_len, channels)
        )
        queries = self.qry_proj(
            torch.cat(
                [
                    self.channel_embed(q_channels.long()),
                    self.time_mlp(q_times.unsqueeze(-1)),
                ],
                dim=-1,
            )
        ).reshape(batch_size, self.pred_len * channels, self.d_model)

        for layer in self.qry_layers:
            queries = layer(queries, obs, obs, key_padding_mask=pad_mask)

        # Mixture weights depend only on observations (marginalization-consistency constraint).
        mix_logits = torch.einsum("bd,cd->bc", obs.mean(dim=1), self.mix_query)
        weights = F.softmax(mix_logits, dim=-1)

        component_preds = []
        for component_idx, head in enumerate(self.component_heads):
            raw = head(queries).squeeze(-1)
            transformed = self.flow_scale[component_idx] * raw + self.flow_shift[component_idx]
            component_preds.append(transformed)
        stacked = torch.stack(component_preds, dim=1)
        pred = (weights.unsqueeze(-1) * stacked).sum(dim=1)
        pred = pred.reshape(batch_size, self.pred_len, channels)
        return pred * std + mean
