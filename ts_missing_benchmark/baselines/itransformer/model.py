"""iTransformer core (ICLR 2024): inverted Transformer for MTS forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out))
        return self.norm2(x + self.dropout(self.ff(x)))


class iTransformerModel(nn.Module):
    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        # Inverted embedding: each variate's time series -> token
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            [_EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(e_layers)]
        )
        self.projection = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev

        # [B, L, C] -> [B, C, L] -> [B, C, d_model]
        enc = self.embed_dropout(self.value_embedding(x.permute(0, 2, 1)))
        for layer in self.encoder:
            enc = layer(enc)
        # [B, C, pred_len] -> [B, pred_len, C]
        out = self.projection(enc).permute(0, 2, 1)[:, :, : self.enc_in]

        out = out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        out = out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return out
