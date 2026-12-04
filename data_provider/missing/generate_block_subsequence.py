"""Generate subsequence block missing data with calibrated PyGrinder factors."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pygrinder import block_missing

from data_provider.time_axis import assert_unique_timestamps


SOURCE_DIR = Path("dataset/forecasting/not_missing")
TARGET_ROOT = Path(
    "dataset/forecasting/preprocess_missing/without_imputation/block_missing/subsequence_missing"
)
TIME_COL = "date"
DEFAULT_SEED = 42
BLOCK_LENGTH = 10
DEFAULT_TOLERANCE = 0.025

BLOCK_WIDTH: dict[str, int] = {
    "ETTh1": 1,
    "ETTh2": 1,
    "ETTm1": 1,
    "ETTm2": 1,
    "electricity": 32,
    "weather": 2,
    "traffic": 86,
    "exchange_rate": 1,
    "national_illness": 1,
    "Solar": 14,
    "Covid-19": 95,
    "NN5": 11,
}

RATIOS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7)


def _ratio_tag(ratio: float) -> str:
    return f"{ratio:g}"


def _generate(
    values: np.ndarray,
    *,
    factor: float,
    block_length: int,
    block_width: int,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    return block_missing(
        values[None].copy(),
        factor=factor,
        block_len=block_length,
        block_width=block_width,
    )[0]


def _actual_missing_rate(
    values: np.ndarray,
    *,
    factor: float,
    block_length: int,
    block_width: int,
    seed: int,
) -> float:
    corrupted = _generate(
        values,
        factor=factor,
        block_length=block_length,
        block_width=block_width,
        seed=seed,
    )
    return float(np.isnan(corrupted).sum() / corrupted.size)


def _calibrate_factor(
    values: np.ndarray,
    *,
    target_ratio: float,
    block_length: int,
    block_width: int,
    seed: int,
    tolerance: float,
    search_iters: int = 10,
    max_expand: int = 14,
) -> tuple[float, float]:
    """Find a factor that makes actual missing rate close to target."""
    cache: dict[float, float] = {}

    def eval_factor(f: float) -> float:
        key = round(f, 12)
        if key not in cache:
            cache[key] = _actual_missing_rate(
                values,
                factor=f,
                block_length=block_length,
                block_width=block_width,
                seed=seed,
            )
        return cache[key]

    low = 0.0
    best_factor = low
    best_val = low
    best_err = abs(target_ratio - low)

    high = 1e-4
    high_val = eval_factor(high)
    high_err = abs(target_ratio - high_val)
    if high_err < best_err:
        best_factor, best_val, best_err = high, high_val, high_err

    for _ in range(max_expand):
        if high_val >= target_ratio:
            break
        low = high
        high *= 2.0
        high_val = eval_factor(high)
        high_err = abs(target_ratio - high_val)
        if high_err < best_err:
            best_factor, best_val, best_err = high, high_val, high_err
    else:
        return best_factor, best_val

    for _ in range(search_iters):
        mid = 0.5 * (low + high)
        mid_val = eval_factor(mid)
        mid_err = abs(target_ratio - mid_val)
        if mid_err < best_err:
            best_factor, best_val, best_err = mid, mid_val, mid_err
        if mid_err <= tolerance:
            break
        if mid_val < target_ratio:
            low = mid
        else:
            high = mid

    return best_factor, best_val


def inject_subseq_blocks(
    src: Path,
    dst: Path,
    target_ratio: float,
    block_length: int,
    block_width: int,
    seed: int,
    tolerance: float,
) -> dict:
    """Generate one subsequence-missing dataset and write it to disk."""
    df = pd.read_csv(src, low_memory=False)
    if TIME_COL not in df.columns:
        raise ValueError(f"{src.name}: missing {TIME_COL!r} column")
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)

    value_cols = [c for c in df.columns if c != TIME_COL]
    values = df[value_cols].to_numpy(dtype=float, copy=True)
    n_steps, n_features = values.shape

    if block_length > n_steps or block_width > n_features:
        raise ValueError(
            f"{src.name}: block ({block_length}x{block_width}) exceeds shape "
            f"({n_steps}x{n_features})"
        )

    factor, actual_ratio = _calibrate_factor(
        values,
        target_ratio=target_ratio,
        block_length=block_length,
        block_width=block_width,
        seed=seed,
        tolerance=tolerance,
    )
    values = _generate(
        values,
        factor=factor,
        block_length=block_length,
        block_width=block_width,
        seed=seed,
    )

    out = df.copy()
    out[value_cols] = values
    assert_unique_timestamps(out, time_col=TIME_COL, source=dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)

    full_nan_rows = int(np.isnan(values).all(axis=1).sum())
    partial_nan_rows = int(
        (np.isnan(values).any(axis=1) & ~np.isnan(values).all(axis=1)).sum()
    )
    return {
        "target_ratio": target_ratio,
        "factor": factor,
        "actual_ratio": actual_ratio,
        "abs_error": abs(actual_ratio - target_ratio),
        "n_steps": n_steps,
        "n_features": n_features,
        "full_nan_rows": full_nan_rows,
        "partial_nan_rows": partial_nan_rows,
    }


def run_ratio(
    ratio: float,
    *,
    block_length: int,
    seed: int,
    tolerance: float,
    overwrite: bool,
) -> None:
    tag = _ratio_tag(ratio)
    target_dir = TARGET_ROOT / f"ratio_{tag}"
    sources = sorted(SOURCE_DIR.glob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSVs found under {SOURCE_DIR}")

    print(f"\n=== ratio={tag} block_len={block_length} -> {target_dir} ===")
    for src in sources:
        if src.stem not in BLOCK_WIDTH:
            raise SystemExit(f"No block_width configured for {src.stem}")
        bw = BLOCK_WIDTH[src.stem]
        dst = target_dir / f"{src.stem}_{tag}.csv"
        if dst.exists() and not overwrite:
            raise SystemExit(
                f"Refusing to overwrite {dst}. Pass --overwrite to replace."
            )
        t0 = time.perf_counter()
        stats = inject_subseq_blocks(
            src,
            dst,
            ratio,
            block_length,
            bw,
            seed,
            tolerance,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"  {src.name:25s} -> {dst.name:30s}  "
            f"shape=({stats['n_steps']:>6,},{stats['n_features']:>4d})  "
            f"block=({block_length},{bw})  "
            f"factor={stats['factor']:.6f}  "
            f"target={stats['target_ratio']:.4%}  "
            f"actual={stats['actual_ratio']:.4%}  "
            f"err={stats['abs_error']:.4%}  "
            f"full_rows={stats['full_nan_rows']:>7,}  "
            f"partial_rows={stats['partial_nan_rows']:>7,}  "
            f"({elapsed:.1f}s)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--ratio", type=float, help="Single ratio in (0, 1).")
    grp.add_argument("--all", action="store_true", help="Run the full RATIOS sweep.")
    parser.add_argument("--block-length", type=int, default=BLOCK_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ratios = RATIOS if args.all else (args.ratio,)
    for r in ratios:
        if not 0 < r < 1:
            raise SystemExit(f"ratio {r} outside (0, 1)")
        run_ratio(
            r,
            block_length=args.block_length,
            seed=args.seed,
            tolerance=args.tolerance,
            overwrite=args.overwrite,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
