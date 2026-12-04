"""Apply SAITS imputation to all CSVs under without_imputation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps
from pypots.imputation import SAITS

from imputation_torch_device import resolve_torch_device, seed_torch, validate_torch_device


SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/SAITS_imputation")
TIME_COL = "date"

DEFAULT_WINDOW_SIZE = 96
DEFAULT_STRIDE = 96
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_D_MODEL = 128
DEFAULT_N_LAYERS = 2
DEFAULT_N_HEADS = 4
DEFAULT_D_FFN = 256
DEFAULT_DROPOUT = 0.1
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


def _build_saits(
    *,
    n_steps: int,
    n_features: int,
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ffn: int,
    dropout: float,
    batch_size: int,
    epochs: int,
    device: str,
    verbose: bool,
) -> SAITS:
    d_k = d_model // n_heads
    d_v = d_model // n_heads
    return SAITS(
        n_steps=n_steps,
        n_features=n_features,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_k=d_k,
        d_v=d_v,
        d_ffn=d_ffn,
        dropout=dropout,
        attn_dropout=dropout,
        batch_size=batch_size,
        epochs=epochs,
        patience=None,
        num_workers=0,
        device=device,
        saving_path=None,
        model_saving_strategy=None,
        verbose=verbose,
    )


def _saits_impute_scaled(
    scaled: np.ndarray,
    *,
    window_size: int,
    stride: int,
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ffn: int,
    dropout: float,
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

    model = _build_saits(
        n_steps=window_size,
        n_features=scaled.shape[1],
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        d_ffn=d_ffn,
        dropout=dropout,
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
    n_layers: int,
    d_model: int,
    n_heads: int,
    d_ffn: int,
    dropout: float,
    batch_size: int,
    epochs: int,
    device: str,
    seed: int,
    verbose: bool,
) -> dict:
    df = pd.read_csv(src, low_memory=False)
    if TIME_COL in df.columns:
        assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)
    # Text metadata columns (e.g. Human_Activity sequence/activity) are all-NaN
    # after numeric coercion; SAITS would invent them as fake channels.
    non_numeric = [
        c for c in data_cols
        if (pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()).any()
    ]
    if non_numeric:
        print(f"drop non-numeric columns {non_numeric} from {src.name}", flush=True)
        df = df.drop(columns=non_numeric)
        data_cols = [c for c in data_cols if c not in non_numeric]

    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    if data_cols:
        numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=float, copy=True)

        scaled, mean, std = _standardize(values)
        imputed_scaled = _saits_impute_scaled(
            scaled,
            window_size=window_size,
            stride=stride,
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_ffn=d_ffn,
            dropout=dropout,
            batch_size=batch_size,
            epochs=epochs,
            device=device,
            seed=seed,
            verbose=verbose,
        )
        imputed_values = imputed_scaled * std + mean
        df[data_cols] = imputed_values

    missing_after = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0

    if TIME_COL in df.columns:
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
    parser.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    parser.add_argument("--d-model", type=int, default=DEFAULT_D_MODEL)
    parser.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    parser.add_argument("--d-ffn", type=int, default=DEFAULT_D_FFN)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--verbose-model", action="store_true")
    parser.add_argument("--source-root", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--target-root", type=Path, default=TARGET_ROOT)
    parser.add_argument(
        "--limit-files",
        type=int,
        default=0,
        help="Optional debug limit; 0 means all files.",
    )
    args = parser.parse_args()
    source_root = args.source_root
    target_root = args.target_root

    if args.d_model % args.n_heads != 0:
        raise SystemExit("--d-model must be divisible by --n-heads")
    if args.window_size <= 0 or args.stride <= 0:
        raise SystemExit("--window-size and --stride must be positive")

    if not source_root.exists():
        raise SystemExit(f"Source directory not found: {source_root}")

    sources = sorted(source_root.rglob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSV files found under {source_root}")
    if args.limit_files > 0:
        sources = sources[: args.limit_files]

    device = resolve_torch_device(args.device)
    validate_torch_device(device)
    print(f"source: {source_root}")
    print(f"target: {target_root}")
    print(
        "params: "
        f"window_size={args.window_size}, stride={args.stride}, "
        f"epochs={args.epochs}, batch_size={args.batch_size}, "
        f"n_layers={args.n_layers}, d_model={args.d_model}, "
        f"n_heads={args.n_heads}, d_ffn={args.d_ffn}, "
        f"dropout={args.dropout}, seed={args.seed}, device={device}"
    )

    total_files = 0
    total_filled = 0
    total_remaining = 0
    for file_idx, src in enumerate(sources):
        rel = src.relative_to(source_root)
        dst = target_root / rel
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
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_ffn=args.d_ffn,
            dropout=args.dropout,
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
