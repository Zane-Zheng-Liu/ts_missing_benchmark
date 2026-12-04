"""Apply mean imputation to all CSVs under without_imputation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from data_provider.time_axis import assert_unique_timestamps


SOURCE_ROOT = Path("dataset/forecasting/preprocess_missing/without_imputation")
TARGET_ROOT = Path("dataset/forecasting/preprocess_missing/Mean_imputation")
TIME_COL = "date"


def impute_csv(src: Path, dst: Path) -> dict:
    df = pd.read_csv(src, low_memory=False)
    assert_unique_timestamps(df, time_col=TIME_COL, source=src)
    data_cols = [c for c in df.columns if c != TIME_COL] if TIME_COL in df.columns else list(df.columns)

    missing_before = int(df[data_cols].isna().to_numpy().sum()) if data_cols else 0
    if data_cols:
        means = df[data_cols].mean(numeric_only=True)
        df[data_cols] = df[data_cols].fillna(means)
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
    args = parser.parse_args()

    if not SOURCE_ROOT.exists():
        raise SystemExit(f"Source directory not found: {SOURCE_ROOT}")

    sources = sorted(SOURCE_ROOT.rglob("*.csv"))
    if not sources:
        raise SystemExit(f"No CSV files found under {SOURCE_ROOT}")

    print(f"source: {SOURCE_ROOT}")
    print(f"target: {TARGET_ROOT}")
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
        stats = impute_csv(src, dst)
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
