"""ASTGI core (ICLR 2026): Adaptive Spatio-Temporal Graph Interactions."""

from __future__ import annotations

import torch
import torch.nn as nn


class ASTGIModel(nn.Module):
    """Missing-aware ASTGI for multivariate windows with observed-point graphs."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 128,
        d_channel: int = 32,
        d_time: int = 32,
        n_layers: int = 2,
        knn: int = 16,
        max_points: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.d_model = d_model
        self.knn = knn
        self.max_points = max_points

        self.channel_embed = nn.Embedding(enc_in, d_channel)
        self.time_mlp = nn.Sequential(nn.Linear(1, d_time), nn.GELU(), nn.Linear(d_time, d_time))
        self.value_mlp = nn.Sequential(nn.Linear(1, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        rel_dim = d_channel + d_time + 2 * d_model
        msg_dim = d_channel + d_time + d_model
        self.score_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(rel_dim, d_model), nn.GELU(), nn.Linear(d_model, 1))
            for _ in range(n_layers)
        )
        self.msg_mlps = nn.ModuleList(
            nn.Sequential(nn.Linear(msg_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            for _ in range(n_layers)
        )
        self.update_mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            for _ in range(n_layers)
        )

        query_dim = d_channel + d_time + d_model
        self.query_score = nn.Sequential(nn.Linear(query_dim, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.query_msg = nn.Sequential(nn.Linear(query_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def _encode(self, times: torch.Tensor, channels: torch.Tensor, values: torch.Tensor):
        position = torch.cat(
            [self.channel_embed(channels), self.time_mlp(times.unsqueeze(-1))],
            dim=-1,
        )
        features = self.value_mlp(values.unsqueeze(-1))
        return position, features

    def _select_points(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Returns padded (B, M) tensors: times, channels, values, valid
        batch_size, seq_len, channels = values.shape
        device = values.device
        max_points = self.max_points

        time_grid = torch.linspace(0.0, 1.0, seq_len, device=device)
        out_times = values.new_zeros(batch_size, max_points)
        out_channels = torch.zeros(batch_size, max_points, dtype=torch.long, device=device)
        out_values = values.new_zeros(batch_size, max_points)
        out_valid = torch.zeros(batch_size, max_points, dtype=torch.bool, device=device)

        for batch_idx in range(batch_size):
            observed = mask[batch_idx].bool()
            t_idx, c_idx = torch.nonzero(observed, as_tuple=True)
            if t_idx.numel() == 0:
                out_valid[batch_idx, 0] = True
                continue
            # Prefer recent observations when capping.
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

    def _propagate(
        self,
        position: torch.Tensor,
        features: torch.Tensor,
        valid: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_points, _ = features.shape
        k = min(self.knn, max(1, int(valid.sum(dim=1).min().item())))
        k = max(1, min(k, n_points))

        dist = torch.cdist(position, position)
        invalid = ~valid
        dist = dist.masked_fill(invalid.unsqueeze(1) | invalid.unsqueeze(2), float("inf"))
        eye = torch.eye(n_points, device=features.device, dtype=torch.bool).unsqueeze(0)
        dist = dist.masked_fill(eye, float("inf"))
        _, knn_idx = torch.topk(dist, k=k, dim=-1, largest=False)

        # Causal: neighbor time must be strictly earlier.
        neighbor_times = torch.gather(times.unsqueeze(1).expand(-1, n_points, -1), 2, knn_idx)
        causal = neighbor_times < times.unsqueeze(-1)

        batch_ids = torch.arange(batch_size, device=features.device)[:, None, None].expand(-1, n_points, k)
        for score_mlp, msg_mlp, update_mlp in zip(self.score_mlps, self.msg_mlps, self.update_mlps):
            h_j = features[batch_ids, knn_idx]
            p_j = position[batch_ids, knn_idx]
            p_i = position.unsqueeze(2).expand(-1, -1, k, -1)
            h_i = features.unsqueeze(2).expand(-1, -1, k, -1)

            rel = torch.cat([p_i - p_j, h_i, h_j], dim=-1)
            scores = score_mlp(rel).squeeze(-1)
            scores = scores.masked_fill(~causal, float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            weights = torch.nan_to_num(weights, nan=0.0)

            messages = msg_mlp(torch.cat([p_i - p_j, h_j], dim=-1))
            aggregated = (weights.unsqueeze(-1) * messages).sum(dim=2)
            features = update_mlp(torch.cat([features, aggregated], dim=-1)) + features
            features = features * valid.unsqueeze(-1)
        return features

    def _query_predict(
        self,
        position: torch.Tensor,
        features: torch.Tensor,
        valid: torch.Tensor,
        query_position: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, n_points, _ = features.shape
        n_query = query_position.shape[1]
        k = min(self.knn, max(1, int(valid.sum(dim=1).min().item())))
        k = max(1, min(k, n_points))

        dist = torch.cdist(query_position, position)
        dist = dist.masked_fill(~valid.unsqueeze(1), float("inf"))
        _, knn_idx = torch.topk(dist, k=k, dim=-1, largest=False)

        batch_ids = torch.arange(batch_size, device=features.device)[:, None, None].expand(-1, n_query, k)
        h_j = features[batch_ids, knn_idx]
        p_j = position[batch_ids, knn_idx]
        p_i = query_position.unsqueeze(2).expand(-1, -1, k, -1)
        rel = torch.cat([p_i - p_j, h_j], dim=-1)
        weights = torch.softmax(self.query_score(rel).squeeze(-1), dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        aggregated = (weights.unsqueeze(-1) * self.query_msg(rel)).sum(dim=2)
        return self.head(aggregated).squeeze(-1)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = values.shape
        device = values.device

        counts = mask.sum(dim=1).clamp(min=1.0)
        mean = (values * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        var = (((values - mean) ** 2) * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        std = torch.sqrt(var + 1e-5)
        x = ((values - mean) / std) * mask

        times, channel_ids, point_values, valid = self._select_points(x, mask)
        position, features = self._encode(times, channel_ids, point_values)
        position = position * valid.unsqueeze(-1)
        features = features * valid.unsqueeze(-1)
        features = self._propagate(position, features, valid, times)

        future = torch.linspace(1.0, 1.0 + self.pred_len / max(seq_len, 1), self.pred_len, device=device)
        q_times = future.view(1, self.pred_len, 1).expand(batch_size, self.pred_len, channels)
        q_channels = (
            torch.arange(channels, device=device).view(1, 1, channels).expand(batch_size, self.pred_len, channels)
        )
        query_position = torch.cat(
            [
                self.channel_embed(q_channels.long()),
                self.time_mlp(q_times.reshape(batch_size, -1, 1)).reshape(
                    batch_size, self.pred_len, channels, -1
                ),
            ],
            dim=-1,
        ).reshape(batch_size, self.pred_len * channels, -1)

        pred = self._query_predict(position, features, valid, query_position)
        pred = pred.reshape(batch_size, self.pred_len, channels)
        return pred * std + mean
