"""Add MCAR (point) holes to every CSV in dataset/forecasting/not_missing/."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pygrinder import mcar

from data_provider.time_axis import assert_unique_timestamps


SOURCE_DIR = Path("dataset/forecasting/not_missing")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation/point_missing")
TIME_COL = "date"
DEFAULT_SEED = 42

# Tags double as directory / suffix via f"{r:g}" -> "0.05", "0.1", ...
# Layout: point_missing/ratio_<tag>/<dataset>_<tag>.csv
RATIOS: tuple[float, ...] = (
    0.05,  # sanity
    0.1,   # low
    0.3,   # moderate
    0.5,   # half missing
    0.7,   # heavy
    0.9,   # near-empty
)


def _ratio_tag(ratio: float) -> str:
    return f"{ratio:g}"


def inject_mcar(src: Path, dst: Path, ratio: float, seed: int) -> dict:
    df = pd.read_csv(src, low_memory=False)
    if TIME_COL not in df.columns:
        raise ValueError(f"{src.name}: missing {TIME_COL!r} column")
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)

    value_cols = [c for c in df.columns if c != TIME_COL]
    values = df[value_cols].to_numpy(dtype=float, copy=True)

    np.random.seed(seed)
    corrupted = mcar(values, p=ratio)

    out = df.copy()
    out[value_cols] = corrupted
    assert_unique_timestamps(out, time_col=TIME_COL, source=dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)

    new_nan = int(np.isnan(corrupted).sum() - np.isnan(values).sum())
    return {
        "src_rows": len(df),
        "value_cols": len(value_cols),
        "total_cells": values.size,
        "new_nan_cells": new_nan,
        "actual_ratio": new_nan / values.size if values.size else 0.0,
    }


def run_ratio(ratio: float, *, seed: int, overwrite: bool) -> None:
    tag = _ratio_tag(ratio)
    target_dir = TARGET_ROOT / f"ratio_{tag}"
    sources = sorted(SOURCE_DIR.glob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSVs found under {SOURCE_DIR}")

    print(f"\n=== ratio={tag} -> {target_dir} ===")
    for src in sources:
        dst = target_dir / f"{src.stem}_{tag}.csv"
        if dst.exists() and not overwrite:
            raise SystemExit(
                f"Refusing to overwrite {dst}. Pass --overwrite to replace."
            )
        t0 = time.perf_counter()
        stats = inject_mcar(src, dst, ratio, seed)
        elapsed = time.perf_counter() - t0
        print(
            f"  {src.name:25s} -> {dst.name:30s}  "
            f"new_NaN={stats['new_nan_cells']:>10,}/{stats['total_cells']:>11,}  "
            f"actual={stats['actual_ratio']:.4%}  ({elapsed:.1f}s)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--ratio", type=float, help="Single MCAR ratio in (0, 1).")
    target.add_argument("--all", action="store_true", help="Run the full RATIOS sweep.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ratios = RATIOS if args.all else (args.ratio,)
    for r in ratios:
        if not 0 < r < 1:
            raise SystemExit(f"ratio {r} outside (0, 1)")
        run_ratio(r, seed=args.seed, overwrite=args.overwrite)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
