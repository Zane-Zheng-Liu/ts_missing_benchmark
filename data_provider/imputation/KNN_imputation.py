"""Apply KNN imputation to all CSVs under without_imputation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps
from sklearn.impute import KNNImputer


SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/KNN_imputation")
TIME_COL = "date"
DEFAULT_NEIGHBORS = 5
DEFAULT_WEIGHTS = "distance"
DEFAULT_CHUNK_ROWS = 2000


def _build_imputer(neighbors: int, weights: str) -> KNNImputer:
    try:
        return KNNImputer(
            n_neighbors=neighbors,
            weights=weights,
            keep_empty_features=True,
        )
    except TypeError:
        return KNNImputer(n_neighbors=neighbors, weights=weights)


def _standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col_mean = np.nanmean(values, axis=0)
    col_std = np.nanstd(values, axis=0)
    safe_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    safe_std = np.where((col_std == 0) | np.isnan(col_std), 1.0, col_std)
    scaled = (values - safe_mean) / safe_std
    return scaled, safe_mean, safe_std


def _knn_impute_scaled(
    scaled: np.ndarray,
    *,
    neighbors: int,
    weights: str,
    chunk_rows: int,
) -> np.ndarray:
    n_rows = scaled.shape[0]
    if n_rows <= chunk_rows:
        return _build_imputer(neighbors, weights).fit_transform(scaled)

    out = scaled.copy()
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        chunk = scaled[start:end]
        if not np.isnan(chunk).any():
            continue
        out[start:end] = _build_imputer(neighbors, weights).fit_transform(chunk)
    return out


def impute_csv(
    src: Path,
    dst: Path,
    *,
    neighbors: int,
    weights: str,
    chunk_rows: int,
) -> dict:
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    if data_cols:
        numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=float, copy=True)

        scaled, mean, std = _standardize(values)
        imputed_scaled = _knn_impute_scaled(
            scaled,
            neighbors=neighbors,
            weights=weights,
            chunk_rows=chunk_rows,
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
    parser.add_argument("--n-neighbors", type=int, default=DEFAULT_NEIGHBORS)
    parser.add_argument("--weights", choices=("uniform", "distance"), default=DEFAULT_WEIGHTS)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    parser.add_argument(
        "--limit-files",
        type=int,
        default=0,
        help="Optional debug limit; 0 means all files.",
    )
    args = parser.parse_args()

    if not SOURCE_ROOT.exists():
        raise SystemExit(f"Source directory not found: {SOURCE_ROOT}")

    sources = sorted(SOURCE_ROOT.rglob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSV files found under {SOURCE_ROOT}")
    if args.limit_files > 0:
        sources = sources[: args.limit_files]

    print(f"source: {SOURCE_ROOT}")
    print(f"target: {TARGET_ROOT}")
    print(
        f"params: n_neighbors={args.n_neighbors}, weights={args.weights}, "
        f"chunk_rows={args.chunk_rows}"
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

        t0 = time.perf_counter()
        stats = impute_csv(
            src,
            dst,
            neighbors=args.n_neighbors,
            weights=args.weights,
            chunk_rows=args.chunk_rows,
        )
        elapsed = time.perf_counter() - t0
        total_files += 1
        total_filled += stats["filled"]
        total_remaining += stats["remaining"]
        print(
            f"{rel.as_posix():90s} "
            f"filled={stats['filled']:>10,} remaining={stats['remaining']:>10,} "
            f"rows={stats['rows']:>7,} ({elapsed:.1f}s)"
        )

    print(f"\ncompleted files: {total_files}")
    print(f"total filled cells: {total_filled:,}")
    print(f"total remaining NaN: {total_remaining:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
