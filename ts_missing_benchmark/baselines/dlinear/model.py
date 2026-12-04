"""DLinear core module (Zeng et al., AAAI 2023)."""

from __future__ import annotations

import torch
import torch.nn as nn


class _MovingAvg(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, channels)
        front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        return self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)


class _SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.moving_avg = _MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x)
        return x - trend, trend


class DLinearModel(nn.Module):
    """DLinear: seasonal + trend linear forecaster with series decomposition."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        kernel_size: int = 25,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.individual = individual
        self.decomp = _SeriesDecomp(kernel_size)

        if individual:
            self.seasonal = nn.ModuleList(nn.Linear(seq_len, pred_len) for _ in range(enc_in))
            self.trend = nn.ModuleList(nn.Linear(seq_len, pred_len) for _ in range(enc_in))
        else:
            self.seasonal = nn.Linear(seq_len, pred_len)
            self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, enc_in)
        seasonal, trend = self.decomp(x)
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        if self.individual:
            out_s = torch.stack(
                [self.seasonal[i](seasonal[:, i, :]) for i in range(self.enc_in)], dim=1
            )
            out_t = torch.stack(
                [self.trend[i](trend[:, i, :]) for i in range(self.enc_in)], dim=1
            )
        else:
            out_s = self.seasonal(seasonal)
            out_t = self.trend(trend)

        return (out_s + out_t).permute(0, 2, 1)
