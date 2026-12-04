"""Generate irregular missing with PyGrinder under a 7:3 point:block split."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pygrinder import block_missing, mcar

from data_provider.time_axis import assert_unique_timestamps


SOURCE_DIR = Path("dataset/forecasting/not_missing")
TARGET_ROOT = Path(
    "dataset/forecasting/preprocess_missing/without_imputation/Irregular_missing/Main_Experimental_73"
)
TIME_COL = "date"
DEFAULT_SEED = 42
BLOCK_LENGTH = 10
POINT_FRACTION = 0.7
BLOCK_FRACTION = 0.3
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


def _missing_rate(values: np.ndarray) -> float:
    return float(np.isnan(values).sum() / values.size)


def _apply_block(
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


def _apply_point(values: np.ndarray, *, p: float, seed: int) -> np.ndarray:
    np.random.seed(seed)
    return mcar(values.copy(), p=p)


def _calibrate_monotonic(
    eval_fn,
    target: float,
    *,
    lo: float,
    hi: float,
    upper_bound: float = float("inf"),
    tol: float,
    max_expand: int,
    max_iters: int,
) -> tuple[float, float]:
    """Monotonic parameter search with expansion + bisection."""
    cache: dict[float, float] = {}

    def f(x: float) -> float:
        key = round(x, 12)
        if key not in cache:
            cache[key] = eval_fn(x)
        return cache[key]

    eps = 1e-8
    low = max(lo, eps)
    low_val = f(low)
    best_x = low
    best_val = low_val
    best_err = abs(best_val - target)

    high = min(max(hi, low), upper_bound)
    high_val = f(high)
    high_err = abs(high_val - target)
    if high_err < best_err:
        best_x, best_val, best_err = high, high_val, high_err

    for _ in range(max_expand):
        if high_val >= target:
            break
        low = high
        high = min(high * 2.0, upper_bound)
        if high <= low:
            return best_x, best_val
        high_val = f(high)
        high_err = abs(high_val - target)
        if high_err < best_err:
            best_x, best_val, best_err = high, high_val, high_err
    else:
        return best_x, best_val

    for _ in range(max_iters):
        mid = 0.5 * (low + high)
        mid_val = f(mid)
        mid_err = abs(mid_val - target)
        if mid_err < best_err:
            best_x, best_val, best_err = mid, mid_val, mid_err
        if mid_err <= tol:
            break
        if mid_val < target:
            low = mid
        else:
            high = mid
    return best_x, best_val


def inject_irregular(
    src: Path,
    dst: Path,
    target_ratio: float,
    block_length: int,
    block_width: int,
    seed: int,
    tolerance: float,
) -> dict:
    """Generate one irregular-missing dataset and write it to disk."""
    df = pd.read_csv(src, low_memory=False)
    if TIME_COL not in df.columns:
        raise ValueError(f"{src.name}: missing {TIME_COL!r} column")
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)

    value_cols = [c for c in df.columns if c != TIME_COL]
    values = df[value_cols].to_numpy(dtype=float, copy=True)
    # Step 1: calibrate block_missing to approximately 0.3R.
    block_target = BLOCK_FRACTION * target_ratio
    block_factor, block_actual = _calibrate_monotonic(
        lambda x: _missing_rate(
            _apply_block(
                values,
                factor=x,
                block_length=block_length,
                block_width=block_width,
                seed=seed,
            )
        ),
        block_target,
        lo=0.0,
        hi=max(block_target, 1e-4),
        tol=max(tolerance / 2.0, 0.002),
        max_expand=14,
        max_iters=10,
    )
    block_values = _apply_block(
        values,
        factor=block_factor,
        block_length=block_length,
        block_width=block_width,
        seed=seed,
    )

    # Step 2: calibrate mcar on top of block-masked data to hit total R.
    point_p, total_actual = _calibrate_monotonic(
        lambda p: _missing_rate(_apply_point(block_values, p=p, seed=seed + 1)),
        target_ratio,
        lo=1e-8,
        hi=max(1e-4, POINT_FRACTION * target_ratio),
        upper_bound=1.0 - 1e-8,
        tol=tolerance,
        max_expand=16,
        max_iters=12,
    )
    values = _apply_point(block_values, p=point_p, seed=seed + 1)
    total_actual = _missing_rate(values)

    out = df.copy()
    out[value_cols] = values
    assert_unique_timestamps(out, time_col=TIME_COL, source=dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)

    point_actual = total_actual - block_actual
    point_share = point_actual / total_actual if total_actual > 0 else 0.0
    block_share = block_actual / total_actual if total_actual > 0 else 0.0
    return {
        "n_steps": values.shape[0],
        "n_features": values.shape[1],
        "target_ratio": target_ratio,
        "abs_error": abs(total_actual - target_ratio),
        "block_factor": block_factor,
        "point_p": point_p,
        "block_actual": block_actual,
        "point_actual": point_actual,
        "actual_ratio": total_actual,
        "point_share": point_share,
        "block_share": block_share,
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

    print(
        f"\n=== ratio={tag} "
        f"(point target={POINT_FRACTION * ratio:.4f}, "
        f"block target={BLOCK_FRACTION * ratio:.4f}) "
        f"-> {target_dir} ==="
    )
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
        stats = inject_irregular(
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
            f"bw={bw:>3d}  "
            f"block_factor={stats['block_factor']:.6f}  "
            f"point_p={stats['point_p']:.6f}  "
            f"point={stats['point_actual']:.4%}  "
            f"block={stats['block_actual']:.4%}  "
            f"point_share={stats['point_share']:.2%}  "
            f"block_share={stats['block_share']:.2%}  "
            f"total={stats['actual_ratio']:.4%}  "
            f"err={stats['abs_error']:.4%}  "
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
