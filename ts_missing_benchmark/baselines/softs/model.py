"""SOFTS core (NeurIPS 2024): Series-cOre Fused Time Series with STAR."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class STAR(nn.Module):
    def __init__(self, d_series: int, d_core: int) -> None:
        super().__init__()
        self.gen1 = nn.Linear(d_series, d_series)
        self.gen2 = nn.Linear(d_series, d_core)
        self.gen3 = nn.Linear(d_series + d_core, d_series)
        self.gen4 = nn.Linear(d_series, d_series)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _ = input.shape
        combined = self.gen2(F.gelu(self.gen1(input)))
        if self.training:
            ratio = F.softmax(combined, dim=1).permute(0, 2, 1).reshape(-1, channels)
            indices = torch.multinomial(ratio, 1).view(batch_size, -1, 1).permute(0, 2, 1)
            core = torch.gather(combined, 1, indices).repeat(1, channels, 1)
        else:
            weight = F.softmax(combined, dim=1)
            core = torch.sum(combined * weight, dim=1, keepdim=True).repeat(1, channels, 1)
        fused = self.gen4(F.gelu(self.gen3(torch.cat([input, core], dim=-1))))
        return fused


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_core: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.star = STAR(d_model, d_core)
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.star(x))
        y = x = self.norm1(x)
        y = self.dropout(F.gelu(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class SOFTSModel(nn.Module):
    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 128,
        d_core: int = 64,
        d_ff: int = 128,
        e_layers: int = 2,
        dropout: float = 0.05,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.use_norm = use_norm
        self.value_embedding = nn.Linear(seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            [_EncoderLayer(d_model, d_core, d_ff, dropout) for _ in range(e_layers)]
        )
        self.projection = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_norm:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev

        enc = self.embed_dropout(self.value_embedding(x.permute(0, 2, 1)))
        for layer in self.encoder:
            enc = layer(enc)
        out = self.projection(enc).permute(0, 2, 1)[:, :, : self.enc_in]

        if self.use_norm:
            out = out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            out = out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return out
