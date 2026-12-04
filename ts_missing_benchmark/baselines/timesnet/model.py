"""TimesNet core (ICLR 2023): TimesBlock with 2D temporal variation modeling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fft_for_period(x: torch.Tensor, k: int = 2) -> tuple[list[int], torch.Tensor]:
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = abs(xf).mean(0).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = [max(1, int(x.shape[1] // int(idx))) for idx in top_list]
    return period, abs(xf).mean(-1)[:, top_list]


class _InceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_kernels: int = 6) -> None:
        super().__init__()
        self.kernels = nn.ModuleList(
            [
                nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i)
                for i in range(num_kernels)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([kernel(x) for kernel in self.kernels], dim=-1).mean(-1)


class _TimesBlock(nn.Module):
    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        d_model: int,
        d_ff: int,
        top_k: int,
        num_kernels: int,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.k = top_k
        self.conv = nn.Sequential(
            _InceptionBlock(d_model, d_ff, num_kernels=num_kernels),
            nn.GELU(),
            _InceptionBlock(d_ff, d_model, num_kernels=num_kernels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, length, channels = x.shape
        period_list, period_weight = _fft_for_period(x, self.k)
        res = []
        for i in range(self.k):
            period = period_list[i]
            total = self.seq_len + self.pred_len
            if total % period != 0:
                length_pad = ((total // period) + 1) * period
                padding = torch.zeros(
                    batch_size, length_pad - total, channels, device=x.device, dtype=x.dtype
                )
                out = torch.cat([x, padding], dim=1)
            else:
                length_pad = total
                out = x
            out = out.reshape(batch_size, length_pad // period, period, channels).permute(0, 3, 1, 2)
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)
            res.append(out[:, :total, :])
        res = torch.stack(res, dim=-1)
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, length, channels, 1)
        return torch.sum(res * period_weight, dim=-1) + x


class TimesNetModel(nn.Module):
    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 64,
        d_ff: int = 64,
        e_layers: int = 2,
        top_k: int = 5,
        num_kernels: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.e_layers = e_layers
        self.value_embedding = nn.Linear(enc_in, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.model = nn.ModuleList(
            [
                _TimesBlock(
                    seq_len=seq_len,
                    pred_len=pred_len,
                    d_model=d_model,
                    d_ff=d_ff,
                    top_k=top_k,
                    num_kernels=num_kernels,
                )
                for _ in range(e_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.predict_linear = nn.Linear(seq_len, seq_len + pred_len)
        self.projection = nn.Linear(d_model, enc_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev

        enc = self.embed_dropout(self.value_embedding(x))
        enc = self.predict_linear(enc.permute(0, 2, 1)).permute(0, 2, 1)
        for block in self.model:
            enc = self.layer_norm(block(enc))
        dec = self.projection(enc)

        dec = dec * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len + self.seq_len, 1)
        dec = dec + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len + self.seq_len, 1)
        return dec[:, -self.pred_len :, :]
