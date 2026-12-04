"""TimePerceiver core (NeurIPS 2025): latent-bottleneck encoder-decoder."""

from __future__ import annotations

import torch
import torch.nn as nn


class _CrossAttention(nn.Module):
    def __init__(self, num_heads: int, query_dim: int, key_value_dim: int, dropout: float) -> None:
        super().__init__()
        if query_dim % num_heads != 0:
            raise ValueError("query_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_size = query_dim // num_heads
        self.query = nn.Linear(query_dim, query_dim)
        self.key = nn.Linear(key_value_dim, query_dim)
        self.value = nn.Linear(key_value_dim, query_dim)
        self.out = nn.Sequential(nn.Linear(query_dim, query_dim), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, query_input: torch.Tensor, key_value_input: torch.Tensor) -> torch.Tensor:
        batch_size, query_len, _ = query_input.shape
        key_value_len = key_value_input.shape[1]
        query = self.query(query_input).view(batch_size, query_len, self.num_heads, self.head_size).transpose(1, 2)
        key = self.key(key_value_input).view(batch_size, key_value_len, self.num_heads, self.head_size).transpose(1, 2)
        value = self.value(key_value_input).view(batch_size, key_value_len, self.num_heads, self.head_size).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_size**0.5)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(weights, value).transpose(1, 2).contiguous().view(batch_size, query_len, -1)
        return self.out(out)


class _AttentionBlock(nn.Module):
    def __init__(
        self,
        num_heads: int,
        query_dim: int,
        key_value_dim: int,
        mlp_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(query_dim)
        self.key_value_norm = nn.LayerNorm(key_value_dim)
        self.attention = _CrossAttention(num_heads, query_dim, key_value_dim, dropout)
        self.layer_norm2 = nn.LayerNorm(query_dim)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(query_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, query_dim),
        )

    def forward(self, query_input: torch.Tensor, key_value_input: torch.Tensor) -> torch.Tensor:
        query_input = query_input + self.dropout(
            self.attention(self.query_norm(query_input), self.key_value_norm(key_value_input))
        )
        return query_input + self.dropout(self.mlp(self.layer_norm2(query_input)))


class TimePerceiverModel(nn.Module):
    """Missing-aware TimePerceiver for multivariate window forecasting."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        patch_len: int = 16,
        d_model: int = 128,
        d_ff: int = 256,
        n_heads: int = 4,
        num_latents: int = 16,
        latent_dim: int = 64,
        latent_d_ff: int = 128,
        num_latent_blocks: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if seq_len % patch_len != 0 or pred_len % patch_len != 0:
            raise ValueError(
                f"seq_len ({seq_len}) and pred_len ({pred_len}) must be divisible by patch_len ({patch_len})"
            )
        self.patch_len = patch_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.past_patch_num = seq_len // patch_len
        self.future_patch_num = pred_len // patch_len
        self.embed_dim = d_model
        self.num_latent_blocks = num_latent_blocks

        self.latent_array = nn.Parameter(torch.randn(1, num_latents, latent_dim) * 0.02)
        self.patch_positional_embedding = nn.Parameter(
            torch.randn(1, 1, self.past_patch_num + self.future_patch_num, d_model) * 0.02
        )
        self.channel_positional_embedding = nn.Parameter(torch.randn(1, enc_in, 1, d_model) * 0.02)
        self.patch_embedding = nn.Linear(patch_len, d_model)

        self.latent_cross_attention = _AttentionBlock(n_heads, latent_dim, d_model, latent_d_ff, dropout)
        self.latent_attention_blocks = nn.ModuleList(
            [_AttentionBlock(n_heads, latent_dim, latent_dim, latent_d_ff, dropout) for _ in range(3)]
        )
        self.write_cross_attention = _AttentionBlock(n_heads, d_model, latent_dim, d_ff, dropout)
        self.query_cross_attention = _AttentionBlock(n_heads, d_model, d_model, d_ff, dropout)
        self.output_projection = nn.Linear(d_model, patch_len)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, _, channels = values.shape
        counts = mask.sum(dim=1).clamp(min=1.0)
        mean = (values * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        var = (((values - mean) ** 2) * mask).sum(dim=1, keepdim=True) / counts.unsqueeze(1)
        std = torch.sqrt(var + 1e-5)
        x = ((values - mean) / std) * mask

        # (B, C, past_patch_num, patch_len)
        patches = x.transpose(1, 2).unfold(2, self.patch_len, self.patch_len)
        tokens = self.patch_embedding(patches)
        tokens = tokens + self.patch_positional_embedding[:, :, : self.past_patch_num, :]
        tokens = tokens + self.channel_positional_embedding
        tokens = tokens.reshape(batch_size, channels * self.past_patch_num, self.embed_dim)

        latent = self.latent_array.expand(batch_size, -1, -1)
        for _ in range(self.num_latent_blocks):
            latent = self.latent_cross_attention(latent, tokens)
            for block in self.latent_attention_blocks:
                latent = block(latent, latent)
            tokens = self.write_cross_attention(tokens, latent)

        query = (
            self.patch_positional_embedding[:, :, self.past_patch_num :, :]
            + self.channel_positional_embedding
        )
        query = query.expand(batch_size, -1, -1, -1).reshape(
            batch_size * channels, self.future_patch_num, self.embed_dim
        )
        tokens = tokens.reshape(batch_size, channels, self.past_patch_num, self.embed_dim).reshape(
            batch_size * channels, self.past_patch_num, self.embed_dim
        )
        outputs = self.query_cross_attention(query, tokens)
        outputs = self.output_projection(outputs).reshape(batch_size, channels, self.pred_len)
        outputs = outputs.permute(0, 2, 1)
        return outputs * std + mean
