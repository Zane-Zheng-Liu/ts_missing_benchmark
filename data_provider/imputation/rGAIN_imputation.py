"""Apply recurrent GAIN (rGAIN) imputation to all CSVs under without_imputation.

Method name: rgain. Output: preprocess_missing/rGAIN_imputation (mirrors without_imputation).
Implementation: single-file PyTorch GRU GAIN (same layout as SAITS_imputation / BRITS_imputation).
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from imputation_torch_device import resolve_torch_device, seed_torch, validate_torch_device


class RGAINGenerator(nn.Module):
    """Maps concatenated (values, mask, noise) per time step to imputed features."""

    def __init__(
        self,
        *,
        n_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        input_dim = n_features * 3
        drop = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=drop,
        )
        self.fc = nn.Linear(hidden_size, n_features)

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x_cat)
        return self.fc(h)


class RGAINDiscriminator(nn.Module):
    """Predicts per-dimension probability that a value is truly observed."""

    def __init__(
        self,
        *,
        n_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        input_dim = n_features * 2
        drop = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_dim,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=drop,
        )
        self.fc = nn.Linear(hidden_size, n_features)

    def forward(self, x_hint_cat: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x_hint_cat)
        return torch.sigmoid(self.fc(h))


def _sample_hint(mask: torch.Tensor, hint_rate: float) -> torch.Tensor:
    a = torch.bernoulli(torch.full_like(mask, hint_rate))
    return a * mask + (1.0 - a) * 0.5


def _fit_rgain(
    *,
    x_windows: np.ndarray,
    m_windows: np.ndarray,
    valid_windows: np.ndarray,
    n_features: int,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 32,
    generator_lr: float = 1e-3,
    discriminator_lr: float = 1e-3,
    hint_rate: float = 0.9,
    alpha: float = 10.0,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.1,
) -> tuple[RGAINGenerator, RGAINDiscriminator]:
    g = RGAINGenerator(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    d = RGAINDiscriminator(
        n_features=n_features,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    x_t = torch.from_numpy(x_windows).float().to(device)
    m_t = torch.from_numpy(m_windows).float().to(device)
    v_t = torch.from_numpy(valid_windows).float().to(device)

    ds = TensorDataset(x_t, m_t, v_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    opt_g = torch.optim.Adam(g.parameters(), lr=generator_lr, betas=(0.9, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=discriminator_lr, betas=(0.9, 0.999))
    bce = nn.BCELoss(reduction="none")

    g.train()
    d.train()
    for _epoch in range(epochs):
        for x_b, m_b, valid_b in loader:
            b, t, _f = x_b.shape
            vm = valid_b.expand(-1, -1, n_features)
            z = torch.rand(b, t, n_features, device=device)

            x_g = g(torch.cat([x_b, m_b, z], dim=-1))
            x_hat = m_b * x_b + (1.0 - m_b) * x_g.detach()

            hint = _sample_hint(m_b, hint_rate)
            d_out = d(torch.cat([x_hat, hint], dim=-1))

            d_loss_mat = bce(d_out, m_b) * vm
            denom = vm.sum().clamp(min=1.0)
            loss_d = d_loss_mat.sum() / denom

            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            z2 = torch.rand(b, t, n_features, device=device)
            x_g2 = g(torch.cat([x_b, m_b, z2], dim=-1))
            x_bar = m_b * x_b + (1.0 - m_b) * x_g2
            hint2 = _sample_hint(m_b, hint_rate)
            d_out2 = d(torch.cat([x_bar, hint2], dim=-1))

            g_adv_mat = -(1.0 - m_b) * torch.log(d_out2 + 1e-8)
            recon_mat = m_b * (x_b - x_g2) ** 2

            g_loss_mat = (g_adv_mat + alpha * recon_mat) * vm
            loss_g = g_loss_mat.sum() / denom

            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

    return g, d


def _impute_with_rgain(
    generator: RGAINGenerator,
    *,
    x_windows: np.ndarray,
    m_windows: np.ndarray,
    device: torch.device,
    n_features: int,
    batch_size: int = 32,
) -> np.ndarray:
    generator.eval()
    n_win = x_windows.shape[0]
    out = np.empty_like(x_windows)
    with torch.no_grad():
        for start in range(0, n_win, batch_size):
            end = min(start + batch_size, n_win)
            x_b = torch.from_numpy(x_windows[start:end]).float().to(device)
            m_b = torch.from_numpy(m_windows[start:end]).float().to(device)
            b, t, _f = x_b.shape
            z = torch.full((b, t, n_features), 0.5, device=device, dtype=x_b.dtype)
            x_g = generator(torch.cat([x_b, m_b, z], dim=-1))
            x_imp = m_b * x_b + (1.0 - m_b) * x_g
            out[start:end] = x_imp.cpu().numpy()
    return out


LOGGER = logging.getLogger("rgain")
SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/rGAIN_imputation")
TIME_COL = "date"

DEFAULT_WINDOW_SIZE = 96
DEFAULT_STRIDE = 96
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_HIDDEN_SIZE = 128
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.1
DEFAULT_HINT_RATE = 0.9
DEFAULT_ALPHA = 10.0
DEFAULT_GEN_LR = 1e-3
DEFAULT_DISC_LR = 1e-3
DEFAULT_SEED = 42


def _zscore_observed_only(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Per-column mean/std from observed entries only; all-NaN columns use mean=0, std=1."""
    _n_rows, n_feat = values.shape
    mean = np.zeros(n_feat, dtype=np.float64)
    std = np.ones(n_feat, dtype=np.float64)
    all_missing: list[int] = []
    for j in range(n_feat):
        col = values[:, j]
        ok = ~np.isnan(col)
        if not np.any(ok):
            all_missing.append(j)
            continue
        obs = col[ok].astype(np.float64, copy=False)
        mean[j] = float(np.mean(obs))
        s = float(np.std(obs, ddof=0))
        if s == 0.0 or np.isnan(s):
            std[j] = 1.0
        else:
            std[j] = s
    scaled = (values.astype(np.float64) - mean) / std
    return scaled.astype(np.float32), mean, std, all_missing


def _make_windows(
    scaled: np.ndarray,
    *,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Non-overlapping windows; padding with 0 values and mask 0; valid flag for loss."""
    n_rows, n_features = scaled.shape
    if n_rows == 0:
        return (
            np.empty((0, window_size, n_features), dtype=np.float32),
            np.empty((0, window_size, n_features), dtype=np.float32),
            np.empty((0, window_size, 1), dtype=np.float32),
            [],
        )

    xs: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    for start in range(0, n_rows, stride):
        end = min(start + window_size, n_rows)
        valid_len = end - start
        sl = scaled[start:end]
        m_sec = (~np.isnan(sl)).astype(np.float32)
        x_sec = np.nan_to_num(sl, nan=0.0).astype(np.float32)

        x_pad = np.zeros((window_size, n_features), dtype=np.float32)
        m_pad = np.zeros((window_size, n_features), dtype=np.float32)
        v_pad = np.zeros((window_size, 1), dtype=np.float32)
        x_pad[:valid_len] = x_sec
        m_pad[:valid_len] = m_sec
        v_pad[:valid_len, 0] = 1.0

        xs.append(x_pad)
        ms.append(m_pad)
        vs.append(v_pad)
        spans.append((start, end))
        if end == n_rows:
            break

    return (
        np.stack(xs, axis=0),
        np.stack(ms, axis=0),
        np.stack(vs, axis=0),
        spans,
    )


def _restore_windows(
    imputed_windows: np.ndarray,
    spans: list[tuple[int, int]],
    *,
    n_rows: int,
) -> np.ndarray:
    n_features = imputed_windows.shape[2]
    restored = np.zeros((n_rows, n_features), dtype=np.float64)
    counts = np.zeros((n_rows, n_features), dtype=np.float64)

    for window, (start, end) in zip(imputed_windows, spans):
        valid_len = end - start
        restored[start:end] += window[:valid_len]
        counts[start:end] += 1.0

    return np.divide(restored, counts, out=np.zeros_like(restored), where=counts > 0)


def _rgain_impute_scaled(
    scaled: np.ndarray,
    *,
    window_size: int,
    stride: int,
    batch_size: int,
    epochs: int,
    device_str: str,
    seed: int,
    hint_rate: float,
    alpha: float,
    generator_lr: float,
    discriminator_lr: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
) -> np.ndarray:
    x_w, m_w, v_w, spans = _make_windows(scaled, window_size=window_size, stride=stride)
    if len(spans) == 0:
        return np.nan_to_num(scaled, nan=0.0)

    device = torch.device(device_str)
    random.seed(seed)
    seed_torch(seed, device=device_str)

    n_features = scaled.shape[1]
    g, _d = _fit_rgain(
        x_windows=x_w,
        m_windows=m_w,
        valid_windows=v_w,
        n_features=n_features,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        generator_lr=generator_lr,
        discriminator_lr=discriminator_lr,
        hint_rate=hint_rate,
        alpha=alpha,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    imp_w = _impute_with_rgain(
        g,
        x_windows=x_w,
        m_windows=m_w,
        device=device,
        n_features=n_features,
        batch_size=batch_size,
    )
    return _restore_windows(imp_w, spans, n_rows=scaled.shape[0])


def impute_csv(
    src: Path,
    dst: Path,
    *,
    window_size: int,
    stride: int,
    batch_size: int,
    epochs: int,
    device_str: str,
    seed: int,
    hint_rate: float,
    alpha: float,
    generator_lr: float,
    discriminator_lr: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
) -> dict:
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    n_rows = len(df)
    n_features = len(data_cols)
    total_cells = int(n_rows * n_features) if n_features else 0
    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    miss_ratio = (missing_before / total_cells) if total_cells else 0.0

    if not data_cols or missing_before == 0:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return {
            "rows": n_rows,
            "numeric_features": n_features,
            "missing_ratio": miss_ratio,
            "filled": 0,
            "remaining": missing_before,
            "copied": True,
            "all_missing_cols": [],
        }

    numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float, copy=True)

    scaled, mean, std, all_missing_cols = _zscore_observed_only(values)
    if all_missing_cols:
        names = [data_cols[j] for j in all_missing_cols]
        LOGGER.warning(
            "Columns have no observed values; using mean=0, std=1 fallback: %s",
            names,
        )

    raw_missing = np.isnan(values)
    imputed_scaled = _rgain_impute_scaled(
        scaled,
        window_size=window_size,
        stride=stride,
        batch_size=batch_size,
        epochs=epochs,
        device_str=device_str,
        seed=seed,
        hint_rate=hint_rate,
        alpha=alpha,
        generator_lr=generator_lr,
        discriminator_lr=discriminator_lr,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )

    out_scaled = scaled.copy()
    np.copyto(out_scaled, imputed_scaled, where=raw_missing)
    imputed_values = out_scaled.astype(np.float64) * std + mean
    df[data_cols] = imputed_values

    missing_after = int(df[data_cols].isna().to_numpy().sum())

    assert_unique_timestamps(df, time_col=TIME_COL, source=dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)

    return {
        "rows": n_rows,
        "numeric_features": n_features,
        "missing_ratio": miss_ratio,
        "filled": missing_before - missing_after,
        "remaining": missing_after,
        "copied": False,
        "all_missing_cols": all_missing_cols,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--hint-rate", type=float, default=DEFAULT_HINT_RATE)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--generator-lr", type=float, default=DEFAULT_GEN_LR)
    parser.add_argument("--discriminator-lr", type=float, default=DEFAULT_DISC_LR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--limit-files",
        type=int,
        default=0,
        help="Optional debug limit; 0 means all files.",
    )
    args = parser.parse_args()

    if args.window_size <= 0 or args.stride <= 0:
        raise SystemExit("--window-size and --stride must be positive")

    if not SOURCE_ROOT.exists():
        raise SystemExit(f"Source directory not found: {SOURCE_ROOT}")

    sources = sorted(SOURCE_ROOT.rglob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSV files found under {SOURCE_ROOT}")
    if args.limit_files > 0:
        sources = sources[: args.limit_files]

    device_str = resolve_torch_device(args.device)
    validate_torch_device(device_str)

    print(f"method=rgain device={device_str}")
    print(f"input root: {SOURCE_ROOT}")
    print(f"output root: {TARGET_ROOT}")
    print(
        "params: "
        f"window_size={args.window_size}, stride={args.stride}, "
        f"batch_size={args.batch_size}, epochs={args.epochs}, seed={args.seed}, "
        f"hint_rate={args.hint_rate}, alpha={args.alpha}, "
        f"hidden_size={args.hidden_size}, num_layers={args.num_layers}, dropout={args.dropout}"
    )

    total_files = 0
    total_filled = 0
    total_remaining = 0
    for src in sources:
        rel = src.relative_to(SOURCE_ROOT)
        dst = TARGET_ROOT / rel
        if dst.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite {dst}. Use --overwrite to replace outputs."
            )

        print(
            f"\n---\ninput: {src}\noutput: {dst}\n",
            flush=True,
        )
        t0 = time.perf_counter()
        stats = impute_csv(
            src,
            dst,
            window_size=args.window_size,
            stride=args.stride,
            batch_size=args.batch_size,
            epochs=args.epochs,
            device_str=device_str,
            seed=args.seed,
            hint_rate=args.hint_rate,
            alpha=args.alpha,
            generator_lr=args.generator_lr,
            discriminator_lr=args.discriminator_lr,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
        elapsed = time.perf_counter() - t0
        if stats["copied"]:
            print(
                f"no missing values, copied directly | rows={stats['rows']:,} | features={stats['numeric_features']} | "
                f"({elapsed:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"rows={stats['rows']:,} | numeric_features={stats['numeric_features']} | "
                f"missing_ratio_before={stats['missing_ratio']:.6f} | device={device_str} | "
                f"window_size={args.window_size} | batch_size={args.batch_size} | epochs={args.epochs} | "
                f"seed={args.seed}",
                flush=True,
            )
            print(
                f"filled={stats['filled']:,} remaining_nan={stats['remaining']:,} | ({elapsed:.1f}s)",
                flush=True,
            )
        total_files += 1
        total_filled += stats["filled"]
        total_remaining += stats["remaining"]

    print(f"\ncompleted files: {total_files}")
    print(f"total filled cells: {total_filled:,}")
    print(f"total remaining NaN: {total_remaining:,}")
    return 0


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    raise SystemExit(main())
