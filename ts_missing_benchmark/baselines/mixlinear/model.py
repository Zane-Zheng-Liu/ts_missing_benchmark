"""MixLinear core module (adapted from https://github.com/aitianma/MixLinear)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MixLinearModel(nn.Module):
    """Dual-domain MixLinear forecaster."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        period_len: int = 24,
        lpf: int = 1,
        alpha: float = 0.95,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.period_len = period_len
        self.kernel = period_len
        self.lpf = lpf
        self.alpha = alpha

        self.sqrt_seg_num_x = math.ceil(math.sqrt(seq_len / period_len))
        self.sqrt_seg_num_y = math.ceil(math.sqrt(pred_len / period_len))
        self.seg_num_y = math.ceil(pred_len / period_len)

        self.t_linear1 = nn.Linear(self.sqrt_seg_num_x, self.sqrt_seg_num_y, bias=False)
        self.t_linear2 = nn.Linear(self.sqrt_seg_num_x, self.sqrt_seg_num_y, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=self.kernel + 1,
            stride=1,
            padding=int(self.kernel / 2),
            padding_mode="zeros",
            bias=False,
        )
        self.f_linear1 = nn.Linear(self.lpf, 2, bias=False).to(torch.cfloat)
        self.f_linear2 = nn.Linear(2, self.seg_num_y, bias=False).to(torch.cfloat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, enc_in)
        batch_size = x.shape[0]
        seq_mean = torch.mean(x, dim=1, keepdim=True)
        x = (x - seq_mean).permute(0, 2, 1)
        x = self.conv1d(x.reshape(-1, 1, self.seq_len)).reshape(-1, self.enc_in, self.seq_len) + x

        x = x.reshape(batch_size, self.enc_in, -1, self.period_len).permute(0, 1, 3, 2)
        x_o = F.pad(x, (0, self.sqrt_seg_num_x**2 - x.shape[-1], 0, 0, 0, 0))
        x_o = x_o.reshape(batch_size, self.enc_in, self.period_len, self.sqrt_seg_num_x, self.sqrt_seg_num_x)
        x_o = self.t_linear1(x_o).permute(0, 1, 2, 4, 3)
        x_t = self.t_linear2(x_o).permute(0, 1, 2, 4, 3)
        x_t = (
            x_t.reshape(batch_size, self.enc_in, self.period_len, -1)
            .permute(0, 1, 3, 2)
            .reshape(batch_size, self.enc_in, -1)
            .permute(0, 2, 1)
        )

        x_fft = torch.fft.fft(x, dim=3)[:, :, :, : self.lpf]
        x_fft = self.f_linear1(x_fft)
        x_fft = self.f_linear2(x_fft).reshape(batch_size, self.enc_in, self.period_len, -1)
        x_f = torch.fft.ifft(x_fft, dim=3).float()
        x_f = x_f.permute(0, 1, 3, 2).reshape(batch_size, self.enc_in, -1).permute(0, 2, 1)

        output = x_t[:, : self.pred_len, :] * self.alpha + seq_mean + x_f[:, : self.pred_len, :] * (
            1 - self.alpha
        )
        return output[:, : self.pred_len, :]
