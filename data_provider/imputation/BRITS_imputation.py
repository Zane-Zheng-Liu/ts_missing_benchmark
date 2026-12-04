"""Apply BRITS imputation to all CSVs under without_imputation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps
from pypots.imputation import BRITS

from imputation_torch_device import resolve_torch_device, seed_torch, validate_torch_device


SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/BRITS_imputation")
TIME_COL = "date"

DEFAULT_WINDOW_SIZE = 96
DEFAULT_STRIDE = 96
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_RNN_HIDDEN_SIZE = 128
DEFAULT_SEED = 42


def _standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col_mean = np.nanmean(values, axis=0)
    col_std = np.nanstd(values, axis=0)
    safe_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    safe_std = np.where((col_std == 0) | np.isnan(col_std), 1.0, col_std)
    scaled = (values - safe_mean) / safe_std
    return scaled, safe_mean, safe_std


def _make_windows(
    values: np.ndarray,
    *,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    n_rows, n_features = values.shape
    if n_rows == 0:
        return np.empty((0, window_size, n_features), dtype=float), []

    windows = []
    spans = []
    for start in range(0, n_rows, stride):
        end = min(start + window_size, n_rows)
        window = np.full((window_size, n_features), np.nan, dtype=float)
        window[: end - start] = values[start:end]
        windows.append(window)
        spans.append((start, end))
        if end == n_rows:
            break

    return np.stack(windows), spans


def _restore_windows(
    imputed_windows: np.ndarray,
    spans: list[tuple[int, int]],
    *,
    n_rows: int,
) -> np.ndarray:
    n_features = imputed_windows.shape[2]
    restored = np.zeros((n_rows, n_features), dtype=float)
    counts = np.zeros((n_rows, n_features), dtype=float)

    for window, (start, end) in zip(imputed_windows, spans):
        valid_len = end - start
        restored[start:end] += window[:valid_len]
        counts[start:end] += 1.0

    return np.divide(restored, counts, out=np.zeros_like(restored), where=counts > 0)


def _build_brits(
    *,
    n_steps: int,
    n_features: int,
    rnn_hidden_size: int,
    batch_size: int,
    epochs: int,
    device: str,
    verbose: bool,
) -> BRITS:
    return BRITS(
        n_steps=n_steps,
        n_features=n_features,
        rnn_hidden_size=rnn_hidden_size,
        batch_size=batch_size,
        epochs=epochs,
        patience=None,
        num_workers=0,
        device=device,
        saving_path=None,
        model_saving_strategy=None,
        verbose=verbose,
    )


def _brits_impute_scaled(
    scaled: np.ndarray,
    *,
    window_size: int,
    stride: int,
    rnn_hidden_size: int,
    batch_size: int,
    epochs: int,
    device: str,
    seed: int,
    verbose: bool,
) -> np.ndarray:
    if not np.isnan(scaled).any():
        return scaled.copy()

    windows, spans = _make_windows(scaled, window_size=window_size, stride=stride)
    if len(spans) == 0:
        return scaled.copy()

    seed_torch(seed, device=device)

    model = _build_brits(
        n_steps=window_size,
        n_features=scaled.shape[1],
        rnn_hidden_size=rnn_hidden_size,
        batch_size=batch_size,
        epochs=epochs,
        device=device,
        verbose=verbose,
    )
    dataset = {"X": windows}
    model.fit(dataset)
    imputed_windows = model.impute(dataset)
    restored = _restore_windows(imputed_windows, spans, n_rows=scaled.shape[0])

    imputed = scaled.copy()
    missing_mask = np.isnan(imputed)
    imputed[missing_mask] = restored[missing_mask]
    imputed = np.nan_to_num(imputed, nan=0.0)
    return imputed


def impute_csv(
    src: Path,
    dst: Path,
    *,
    window_size: int,
    stride: int,
    rnn_hidden_size: int,
    batch_size: int,
    epochs: int,
    device: str,
    seed: int,
    verbose: bool,
) -> dict:
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    if data_cols:
        numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=float, copy=True)

        scaled, mean, std = _standardize(values)
        imputed_scaled = _brits_impute_scaled(
            scaled,
            window_size=window_size,
            stride=stride,
            rnn_hidden_size=rnn_hidden_size,
            batch_size=batch_size,
            epochs=epochs,
            device=device,
            seed=seed,
            verbose=verbose,
        )
        imputed_values = imputed_scaled * std + mean
        df[data_cols] = imputed_values

    missing_after = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0

    assert_unique_timestamps(df, time_col=TIME_COL, source=dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)

    return {
        "rows": len(df),
        "cols": len(df.columns),
        "filled": missing_before - missing_after,
        "remaining": missing_after,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rnn-hidden-size", type=int, default=DEFAULT_RNN_HIDDEN_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--verbose-model", action="store_true")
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

    device = resolve_torch_device(args.device)
    validate_torch_device(device)
    print(f"source: {SOURCE_ROOT}")
    print(f"target: {TARGET_ROOT}")
    print(
        "params: "
        f"window_size={args.window_size}, stride={args.stride}, "
        f"epochs={args.epochs}, batch_size={args.batch_size}, "
        f"rnn_hidden_size={args.rnn_hidden_size}, "
        f"seed={args.seed}, device={device}"
    )

    total_files = 0
    total_filled = 0
    total_remaining = 0
    for file_idx, src in enumerate(sources):
        rel = src.relative_to(SOURCE_ROOT)
        dst = TARGET_ROOT / rel
        if dst.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite {dst}. Use --overwrite to replace outputs."
            )

        t0 = time.perf_counter()
        stats = impute_csv(
            src,
            dst,
            window_size=args.window_size,
            stride=args.stride,
            rnn_hidden_size=args.rnn_hidden_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            device=device,
            seed=args.seed + file_idx,
            verbose=args.verbose_model,
        )
        elapsed = time.perf_counter() - t0
        total_files += 1
        total_filled += stats["filled"]
        total_remaining += stats["remaining"]
        print(
            f"{rel.as_posix():90s} "
            f"filled={stats['filled']:>10,} remaining={stats['remaining']:>10,} "
            f"rows={stats['rows']:>7,} ({elapsed:.1f}s)",
            flush=True,
        )

    print(f"\ncompleted files: {total_files}")
    print(f"total filled cells: {total_filled:,}")
    print(f"total remaining NaN: {total_remaining:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
