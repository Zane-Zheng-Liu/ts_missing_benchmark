"""Apply CSDI imputation to all CSVs under without_imputation.

PyPOTS CSDI builds attention over (n_features * window_size) positions; very wide CSVs
would OOM. We therefore split variables into contiguous column chunks so each run stays
under --max-attention-tokens (approximate sequence length budget). Chunks are processed
independently (no cross-chunk attention), matching practical use on panel data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps
from pypots.imputation import CSDI

from imputation_torch_device import resolve_torch_device, seed_torch, validate_torch_device


SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/CSDI_imputation")
TIME_COL = "date"

DEFAULT_WINDOW_SIZE = 96
DEFAULT_STRIDE = 96
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_LAYERS = 2
DEFAULT_N_HEADS = 4
DEFAULT_N_CHANNELS = 128
DEFAULT_D_TIME_EMBEDDING = 128
DEFAULT_D_FEATURE_EMBEDDING = 128
DEFAULT_D_DIFFUSION_EMBEDDING = 128
DEFAULT_N_DIFFUSION_STEPS = 50
DEFAULT_TARGET_STRATEGY = "random"
DEFAULT_IS_UNCONDITIONAL = False
DEFAULT_SCHEDULE = "linear"
DEFAULT_BETA_START = 0.0001
DEFAULT_BETA_END = 0.5
DEFAULT_SEED = 42
DEFAULT_MAX_ATTENTION_TOKENS = 2048
MIN_FEATURES_PER_CHUNK = 8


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


def _csdi_imputation_windows(imputed: np.ndarray) -> np.ndarray:
    arr = np.asarray(imputed)
    if arr.ndim == 4:
        if arr.shape[1] == 1:
            return arr[:, 0, :, :]
        return np.mean(arr, axis=1)
    if arr.ndim == 3:
        return arr
    raise ValueError(f"Unexpected CSDI impute output shape {arr.shape}")


def _feature_chunk_width(
    n_features: int,
    *,
    window_size: int,
    max_attention_tokens: int,
) -> int:
    if n_features <= 0:
        return 0
    w = max(1, window_size)
    cap = max(MIN_FEATURES_PER_CHUNK, max_attention_tokens // w)
    return max(1, min(n_features, cap))


def _effective_batch_size(batch_size: int, n_feat: int, window_size: int) -> int:
    seq_tokens = max(1, n_feat * window_size)
    if seq_tokens <= 1024:
        return batch_size
    denom = (seq_tokens * seq_tokens) // 4096 + 1
    cap = max(1, 800_000 // denom)
    return max(1, min(batch_size, cap))


def _build_csdi(
    *,
    n_steps: int,
    n_features: int,
    n_layers: int,
    n_heads: int,
    n_channels: int,
    d_time_embedding: int,
    d_feature_embedding: int,
    d_diffusion_embedding: int,
    n_diffusion_steps: int,
    target_strategy: str,
    is_unconditional: bool,
    schedule: str,
    beta_start: float,
    beta_end: float,
    batch_size: int,
    epochs: int,
    device: str,
    verbose: bool,
) -> CSDI:
    return CSDI(
        n_steps=n_steps,
        n_features=n_features,
        n_layers=n_layers,
        n_heads=n_heads,
        n_channels=n_channels,
        d_time_embedding=d_time_embedding,
        d_feature_embedding=d_feature_embedding,
        d_diffusion_embedding=d_diffusion_embedding,
        n_diffusion_steps=n_diffusion_steps,
        target_strategy=target_strategy,
        is_unconditional=is_unconditional,
        schedule=schedule,
        beta_start=beta_start,
        beta_end=beta_end,
        batch_size=batch_size,
        epochs=epochs,
        patience=None,
        num_workers=0,
        device=device,
        saving_path=None,
        model_saving_strategy=None,
        verbose=verbose,
    )


def _csdi_impute_scaled(
    scaled: np.ndarray,
    *,
    window_size: int,
    stride: int,
    n_layers: int,
    n_heads: int,
    n_channels: int,
    d_time_embedding: int,
    d_feature_embedding: int,
    d_diffusion_embedding: int,
    n_diffusion_steps: int,
    target_strategy: str,
    is_unconditional: bool,
    schedule: str,
    beta_start: float,
    beta_end: float,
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

    eff_batch = _effective_batch_size(batch_size, scaled.shape[1], window_size)

    model = _build_csdi(
        n_steps=window_size,
        n_features=scaled.shape[1],
        n_layers=n_layers,
        n_heads=n_heads,
        n_channels=n_channels,
        d_time_embedding=d_time_embedding,
        d_feature_embedding=d_feature_embedding,
        d_diffusion_embedding=d_diffusion_embedding,
        n_diffusion_steps=n_diffusion_steps,
        target_strategy=target_strategy,
        is_unconditional=is_unconditional,
        schedule=schedule,
        beta_start=beta_start,
        beta_end=beta_end,
        batch_size=eff_batch,
        epochs=epochs,
        device=device,
        verbose=verbose,
    )
    dataset = {"X": windows}
    model.fit(dataset)
    imputed_windows = _csdi_imputation_windows(model.impute(dataset))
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
    n_heads: int,
    n_channels: int,
    d_time_embedding: int,
    d_feature_embedding: int,
    d_diffusion_embedding: int,
    n_diffusion_steps: int,
    target_strategy: str,
    is_unconditional: bool,
    schedule: str,
    beta_start: float,
    beta_end: float,
    batch_size: int,
    epochs: int,
    device: str,
    seed: int,
    verbose: bool,
    max_attention_tokens: int,
    quiet_chunks: bool,
) -> dict:
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    if data_cols:
        numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=float, copy=True)

        scaled, mean, std = _standardize(values)
        n_feat = scaled.shape[1]
        chunk_w = _feature_chunk_width(
            n_feat,
            window_size=window_size,
            max_attention_tokens=max_attention_tokens,
        )
        imputed_scaled = scaled.copy()
        n_chunks = (n_feat + chunk_w - 1) // chunk_w
        for chunk_idx, start in enumerate(range(0, n_feat, chunk_w)):
            end = min(start + chunk_w, n_feat)
            sub = scaled[:, start:end]
            eff_bs = _effective_batch_size(batch_size, sub.shape[1], window_size)
            if not quiet_chunks and (n_chunks > 1 or eff_bs < batch_size):
                print(
                    f"    chunk {chunk_idx + 1}/{n_chunks} cols [{start}:{end}) "
                    f"features={sub.shape[1]} eff_batch_size={eff_bs}",
                    flush=True,
                )
            chunk_seed = seed + chunk_idx * 7919
            sub_imputed = _csdi_impute_scaled(
                sub,
                window_size=window_size,
                stride=stride,
                n_layers=n_layers,
                n_heads=n_heads,
                n_channels=n_channels,
                d_time_embedding=d_time_embedding,
                d_feature_embedding=d_feature_embedding,
                d_diffusion_embedding=d_diffusion_embedding,
                n_diffusion_steps=n_diffusion_steps,
                target_strategy=target_strategy,
                is_unconditional=is_unconditional,
                schedule=schedule,
                beta_start=beta_start,
                beta_end=beta_end,
                batch_size=batch_size,
                epochs=epochs,
                device=device,
                seed=chunk_seed,
                verbose=verbose,
            )
            imputed_scaled[:, start:end] = sub_imputed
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
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip outputs that already exist (no overwrite). Mutually exclusive with --overwrite.",
    )
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--n-layers", type=int, default=DEFAULT_N_LAYERS)
    parser.add_argument("--n-heads", type=int, default=DEFAULT_N_HEADS)
    parser.add_argument("--n-channels", type=int, default=DEFAULT_N_CHANNELS)
    parser.add_argument("--d-time-embedding", type=int, default=DEFAULT_D_TIME_EMBEDDING)
    parser.add_argument("--d-feature-embedding", type=int, default=DEFAULT_D_FEATURE_EMBEDDING)
    parser.add_argument("--d-diffusion-embedding", type=int, default=DEFAULT_D_DIFFUSION_EMBEDDING)
    parser.add_argument("--n-diffusion-steps", type=int, default=DEFAULT_N_DIFFUSION_STEPS)
    parser.add_argument(
        "--target-strategy",
        choices=("random", "mix"),
        default=DEFAULT_TARGET_STRATEGY,
    )
    parser.add_argument(
        "--is-unconditional",
        action="store_true",
        help="Train unconditional diffusion (off by default; use conditional imputation).",
    )
    parser.add_argument(
        "--schedule",
        choices=("linear", "quad"),
        default=DEFAULT_SCHEDULE,
    )
    parser.add_argument("--beta-start", type=float, default=DEFAULT_BETA_START)
    parser.add_argument("--beta-end", type=float, default=DEFAULT_BETA_END)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--verbose-model", action="store_true")
    parser.add_argument(
        "--limit-files",
        type=int,
        default=0,
        help="Optional debug limit; 0 means all files.",
    )
    parser.add_argument(
        "--max-attention-tokens",
        type=int,
        default=DEFAULT_MAX_ATTENTION_TOKENS,
        help=(
            "Approximate max (n_features_chunk * window_size) per CSDI run; "
            "wide tables are split into contiguous column chunks."
        ),
    )
    parser.add_argument(
        "--quiet-chunks",
        action="store_true",
        help="Do not print per-chunk progress lines.",
    )
    args = parser.parse_args()

    if args.overwrite and args.skip_existing:
        raise SystemExit("Use only one of --overwrite or --skip-existing.")

    if args.window_size <= 0 or args.stride <= 0:
        raise SystemExit("--window-size and --stride must be positive")
    if args.n_diffusion_steps <= 0:
        raise SystemExit("--n-diffusion-steps must be positive")
    if args.max_attention_tokens < args.window_size:
        raise SystemExit("--max-attention-tokens must be >= --window-size")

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
        f"n_layers={args.n_layers}, n_heads={args.n_heads}, n_channels={args.n_channels}, "
        f"d_time_embedding={args.d_time_embedding}, "
        f"d_feature_embedding={args.d_feature_embedding}, "
        f"d_diffusion_embedding={args.d_diffusion_embedding}, "
        f"n_diffusion_steps={args.n_diffusion_steps}, "
        f"target_strategy={args.target_strategy}, "
        f"is_unconditional={args.is_unconditional}, schedule={args.schedule}, "
        f"beta_start={args.beta_start}, beta_end={args.beta_end}, "
        f"max_attention_tokens={args.max_attention_tokens}, "
        f"seed={args.seed}, device={device}, "
        f"overwrite={args.overwrite}, skip_existing={args.skip_existing}"
    )

    total_files = 0
    skipped_files = 0
    total_filled = 0
    total_remaining = 0
    for file_idx, src in enumerate(sources):
        rel = src.relative_to(SOURCE_ROOT)
        dst = TARGET_ROOT / rel
        if dst.exists():
            if args.overwrite:
                pass
            elif args.skip_existing:
                skipped_files += 1
                print(
                    f"{rel.as_posix():90s} "
                    f"skipped (output exists)",
                    flush=True,
                )
                continue
            raise SystemExit(
                f"Refusing to overwrite {dst}. Use --overwrite or --skip-existing."
            )

        t0 = time.perf_counter()
        stats = impute_csv(
            src,
            dst,
            window_size=args.window_size,
            stride=args.stride,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            n_channels=args.n_channels,
            d_time_embedding=args.d_time_embedding,
            d_feature_embedding=args.d_feature_embedding,
            d_diffusion_embedding=args.d_diffusion_embedding,
            n_diffusion_steps=args.n_diffusion_steps,
            target_strategy=args.target_strategy,
            is_unconditional=args.is_unconditional,
            schedule=args.schedule,
            beta_start=args.beta_start,
            beta_end=args.beta_end,
            batch_size=args.batch_size,
            epochs=args.epochs,
            device=device,
            seed=args.seed + file_idx,
            verbose=args.verbose_model,
            max_attention_tokens=args.max_attention_tokens,
            quiet_chunks=args.quiet_chunks,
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
    print(f"skipped files (already existed): {skipped_files}")
    print(f"total filled cells: {total_filled:,}")
    print(f"total remaining NaN: {total_remaining:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
