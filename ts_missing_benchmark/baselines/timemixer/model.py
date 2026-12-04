"""TimeMixer core (ICLR 2024): multiscale PDM + FMM for forecasting."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _MovingAvg(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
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


class _MultiScaleSeasonMixing(nn.Module):
    def __init__(self, seq_len: int, down_sampling_window: int, down_sampling_layers: int) -> None:
        super().__init__()
        self.down_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        seq_len // (down_sampling_window**i),
                        seq_len // (down_sampling_window ** (i + 1)),
                    ),
                    nn.GELU(),
                    nn.Linear(
                        seq_len // (down_sampling_window ** (i + 1)),
                        seq_len // (down_sampling_window ** (i + 1)),
                    ),
                )
                for i in range(down_sampling_layers)
            ]
        )

    def forward(self, season_list: list[torch.Tensor]) -> list[torch.Tensor]:
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]
        for i in range(len(season_list) - 1):
            out_low = out_low + self.down_sampling_layers[i](out_high)
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))
        return out_season_list


class _MultiScaleTrendMixing(nn.Module):
    def __init__(self, seq_len: int, down_sampling_window: int, down_sampling_layers: int) -> None:
        super().__init__()
        self.up_sampling_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        seq_len // (down_sampling_window ** (i + 1)),
                        seq_len // (down_sampling_window**i),
                    ),
                    nn.GELU(),
                    nn.Linear(
                        seq_len // (down_sampling_window**i),
                        seq_len // (down_sampling_window**i),
                    ),
                )
                for i in reversed(range(down_sampling_layers))
            ]
        )

    def forward(self, trend_list: list[torch.Tensor]) -> list[torch.Tensor]:
        trend_rev = list(reversed(trend_list))
        out_low = trend_rev[0]
        out_high = trend_rev[1]
        out_trend_list = [out_low.permute(0, 2, 1)]
        for i in range(len(trend_rev) - 1):
            out_high = out_high + self.up_sampling_layers[i](out_low)
            out_low = out_high
            if i + 2 <= len(trend_rev) - 1:
                out_high = trend_rev[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))
        out_trend_list.reverse()
        return out_trend_list


class _PastDecomposableMixing(nn.Module):
    def __init__(
        self,
        *,
        seq_len: int,
        d_model: int,
        d_ff: int,
        dropout: float,
        moving_avg: int,
        down_sampling_window: int,
        down_sampling_layers: int,
    ) -> None:
        super().__init__()
        self.decomp = _SeriesDecomp(moving_avg)
        self.mixing_season = _MultiScaleSeasonMixing(seq_len, down_sampling_window, down_sampling_layers)
        self.mixing_trend = _MultiScaleTrendMixing(seq_len, down_sampling_window, down_sampling_layers)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_list: list[torch.Tensor]) -> list[torch.Tensor]:
        season_list = []
        trend_list = []
        lengths = []
        for x in x_list:
            lengths.append(x.shape[1])
            season, trend = self.decomp(x)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))
        out_season = self.mixing_season(season_list)
        out_trend = self.mixing_trend(trend_list)
        out_list = []
        for ori, season, trend, length in zip(x_list, out_season, out_trend, lengths):
            mixed = season + trend
            out_list.append((ori + self.out_cross_layer(mixed))[:, :length, :])
        return out_list


class TimeMixerModel(nn.Module):
    """Channel-independent TimeMixer for complete multivariate windows."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 32,
        d_ff: int = 64,
        e_layers: int = 2,
        dropout: float = 0.1,
        moving_avg: int = 25,
        down_sampling_layers: int = 2,
        down_sampling_window: int = 2,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        factor = down_sampling_window**down_sampling_layers
        if seq_len % factor != 0:
            raise ValueError(
                f"seq_len ({seq_len}) must be divisible by "
                f"down_sampling_window**down_sampling_layers ({factor})"
            )
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.down_sampling_window = down_sampling_window
        self.down_sampling_layers = down_sampling_layers
        self.use_norm = use_norm
        self.e_layers = e_layers

        self.value_embedding = nn.Linear(1, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.pdm_blocks = nn.ModuleList(
            [
                _PastDecomposableMixing(
                    seq_len=seq_len,
                    d_model=d_model,
                    d_ff=d_ff,
                    dropout=dropout,
                    moving_avg=moving_avg,
                    down_sampling_window=down_sampling_window,
                    down_sampling_layers=down_sampling_layers,
                )
                for _ in range(e_layers)
            ]
        )
        self.predict_layers = nn.ModuleList(
            [
                nn.Linear(seq_len // (down_sampling_window**i), pred_len)
                for i in range(down_sampling_layers + 1)
            ]
        )
        self.projection = nn.Linear(d_model, 1)

    def _multi_scale(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: (B, T, C) -> list of (B, T_i, C)
        scales = [x]
        cur = x.permute(0, 2, 1)
        for _ in range(self.down_sampling_layers):
            cur = F.avg_pool1d(cur, kernel_size=self.down_sampling_window)
            scales.append(cur.permute(0, 2, 1))
        return scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, channels = x.shape
        if self.use_norm:
            means = x.mean(1, keepdim=True).detach()
            x = x - means
            stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x = x / stdev

        scales = self._multi_scale(x)
        x_list = []
        for scale in scales:
            # channel independence: (B*C, T, 1)
            reshaped = scale.permute(0, 2, 1).reshape(batch_size * channels, scale.shape[1], 1)
            x_list.append(reshaped)

        enc_list = [self.embed_dropout(self.value_embedding(item)) for item in x_list]
        for block in self.pdm_blocks:
            enc_list = block(enc_list)

        preds = []
        for i, enc in enumerate(enc_list):
            dec = self.predict_layers[i](enc.permute(0, 2, 1)).permute(0, 2, 1)
            dec = self.projection(dec)
            dec = dec.reshape(batch_size, channels, self.pred_len).permute(0, 2, 1)
            preds.append(dec)
        out = torch.stack(preds, dim=-1).sum(dim=-1)

        if self.use_norm:
            out = out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            out = out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return out
