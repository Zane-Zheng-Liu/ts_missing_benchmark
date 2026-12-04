"""Apply matrix factorization imputation to all CSVs under without_imputation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.time_axis import assert_unique_timestamps


SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/MF_imputation")
TIME_COL = "date"
DEFAULT_RANK = 5
DEFAULT_REG = 0.1
DEFAULT_MAX_ITER = 100
DEFAULT_TOL = 1e-4
DEFAULT_SEED = 42


def _standardize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    col_mean = np.nanmean(values, axis=0)
    col_std = np.nanstd(values, axis=0)
    safe_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    safe_std = np.where((col_std == 0) | np.isnan(col_std), 1.0, col_std)
    scaled = (values - safe_mean) / safe_std
    return scaled, safe_mean, safe_std


def _solve_factor(
    fixed_factors: np.ndarray,
    observed_values: np.ndarray,
    observed_mask: np.ndarray,
    rank: int,
    reg: float,
) -> np.ndarray:
    factors = np.zeros((observed_values.shape[0], rank), dtype=float)
    eye = np.eye(rank, dtype=float)

    for idx in range(observed_values.shape[0]):
        observed = observed_mask[idx]
        if not observed.any():
            continue

        fixed = fixed_factors[observed]
        values = observed_values[idx, observed]
        lhs = fixed.T @ fixed + reg * eye
        rhs = fixed.T @ values
        factors[idx] = np.linalg.solve(lhs, rhs)

    return factors


def _masked_mf_impute_scaled(
    scaled: np.ndarray,
    *,
    rank: int,
    reg: float,
    max_iter: int,
    tol: float,
    random_state: int,
) -> np.ndarray:
    observed_mask = ~np.isnan(scaled)
    if observed_mask.all():
        return scaled.copy()

    n_rows, n_cols = scaled.shape
    effective_rank = max(1, min(rank, n_rows, n_cols))
    observed_values = np.where(observed_mask, scaled, 0.0)

    rng = np.random.default_rng(random_state)
    col_factors = rng.normal(0.0, 0.1, size=(n_cols, effective_rank))
    previous_rmse = np.inf

    for _ in range(max_iter):
        row_factors = _solve_factor(
            col_factors,
            observed_values,
            observed_mask,
            effective_rank,
            reg,
        )
        col_factors = _solve_factor(
            row_factors,
            observed_values.T,
            observed_mask.T,
            effective_rank,
            reg,
        )

        reconstructed = row_factors @ col_factors.T
        residual = reconstructed[observed_mask] - scaled[observed_mask]
        rmse = float(np.sqrt(np.mean(residual * residual))) if residual.size else 0.0
        if abs(previous_rmse - rmse) < tol:
            break
        previous_rmse = rmse

    imputed = scaled.copy()
    reconstructed = row_factors @ col_factors.T
    imputed[~observed_mask] = reconstructed[~observed_mask]
    imputed = np.nan_to_num(imputed, nan=0.0)
    return imputed


def impute_csv(
    src: Path,
    dst: Path,
    *,
    rank: int,
    reg: float,
    max_iter: int,
    tol: float,
    random_state: int,
) -> dict:
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    if data_cols:
        numeric = df[data_cols].apply(pd.to_numeric, errors="coerce")
        values = numeric.to_numpy(dtype=float, copy=True)

        scaled, mean, std = _standardize(values)
        imputed_scaled = _masked_mf_impute_scaled(
            scaled,
            rank=rank,
            reg=reg,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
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
    parser.add_argument("--rank", type=int, default=DEFAULT_RANK)
    parser.add_argument("--reg", type=float, default=DEFAULT_REG)
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    parser.add_argument("--tol", type=float, default=DEFAULT_TOL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
        "params: "
        f"rank={args.rank}, reg={args.reg}, max_iter={args.max_iter}, "
        f"tol={args.tol}, seed={args.seed}"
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
            rank=args.rank,
            reg=args.reg,
            max_iter=args.max_iter,
            tol=args.tol,
            random_state=args.seed + file_idx,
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
