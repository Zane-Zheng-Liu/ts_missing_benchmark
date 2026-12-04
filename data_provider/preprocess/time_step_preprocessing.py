"""Insert time-only rows into source CSVs that skip ahead in time.

For each gap whose delta exceeds ``no_insert_threshold`` we insert
``round(delta / canonical_step) - 1`` rows that have only the time column
filled. Output goes to ``dataset/forecasting/aligned/`` mirroring the source
filename.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ORIGINAL_DIR = Path("dataset/forecasting/original")
ALIGNED_DIR = Path("dataset/forecasting/aligned")


@dataclass(frozen=True)
class Plan:
    name: str
    time_col: str
    canonical_step: pd.Timedelta
    no_insert_threshold: pd.Timedelta
    date_format: str


PLANS: tuple[Plan, ...] = (
    Plan(
        name="weather.csv",
        time_col="date",
        canonical_step=pd.Timedelta("10min"),
        no_insert_threshold=pd.Timedelta("10min") + pd.Timedelta("30s"),
        date_format="%Y-%m-%d %H:%M:%S",
    ),
    Plan(
        name="Human_Activity.csv",
        time_col="date",
        canonical_step=pd.Timedelta("27ms"),
        no_insert_threshold=pd.Timedelta("30ms"),
        date_format="%Y-%m-%d %H:%M:%S.%f",
    ),
)


def _gap_timestamps(
    sorted_dt: pd.Series,
    canonical_step: pd.Timedelta,
    no_insert_threshold: pd.Timedelta,
) -> list[pd.Timestamp]:
    deltas = sorted_dt.diff()
    n_steps = (deltas / canonical_step).round().fillna(0).astype("int64")
    irregular = np.flatnonzero(
        ((deltas > no_insert_threshold) & (n_steps > 1)).to_numpy()
    )

    dt_arr = sorted_dt.to_numpy()
    n_steps_arr = n_steps.to_numpy()
    return [
        dt_arr[i - 1] + canonical_step * k
        for i in irregular
        for k in range(1, int(n_steps_arr[i]))
    ]


def _format_time(series: pd.Series, plan: Plan) -> pd.Series:
    formatted = series.dt.strftime(plan.date_format)
    # pandas %f always yields 6-digit microseconds; truncate to millisecond
    # precision to match the source files' formatting.
    if plan.date_format.endswith(".%f"):
        formatted = formatted.str.slice(stop=-3)
    return formatted


def align_dataset(plan: Plan, src: Path, dst: Path) -> dict:
    df = pd.read_csv(src, low_memory=False)
    if plan.time_col not in df.columns:
        raise ValueError(f"{src.name}: time column {plan.time_col!r} not found")

    df["_dt"] = pd.to_datetime(df[plan.time_col], errors="coerce")
    invalid = int(df["_dt"].isna().sum())
    df = df.dropna(subset=["_dt"]).sort_values("_dt").reset_index(drop=True)
    src_rows = len(df)

    new_ts = _gap_timestamps(df["_dt"], plan.canonical_step, plan.no_insert_threshold)
    if new_ts:
        inserts = pd.DataFrame(
            {col: pd.NA for col in df.columns},
            index=range(len(new_ts)),
        )
        inserts["_dt"] = pd.to_datetime(new_ts)
        inserts[plan.time_col] = _format_time(inserts["_dt"], plan)
        df = pd.concat([df, inserts[df.columns]], ignore_index=True)

    df = df.sort_values("_dt").reset_index(drop=True)
    n_dup = int(df["_dt"].duplicated().sum())
    if n_dup:
        raise ValueError(
            f"{src.name}: alignment produced {n_dup} duplicated timestamps; "
            "refusing to write. Check gap-insert logic / source duplicates."
        )
    df = df.drop(columns=["_dt"])

    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)

    return {
        "src_rows": src_rows,
        "inserted_rows": len(new_ts),
        "out_rows": len(df),
        "invalid_dates_dropped": invalid,
        "out_size_mb": dst.stat().st_size / 1e6,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for plan in PLANS:
        src = ORIGINAL_DIR / plan.name
        dst = ALIGNED_DIR / plan.name
        if dst.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite {dst}. Pass --overwrite to replace."
            )

        print(f"\n[{plan.name}]")
        print(f"  src   : {src}")
        print(f"  dst   : {dst}")
        print(
            f"  rule  : insert when delta > {plan.no_insert_threshold} "
            f"(canonical step {plan.canonical_step})"
        )

        t0 = time.perf_counter()
        stats = align_dataset(plan, src, dst)
        elapsed = time.perf_counter() - t0
        print(
            f"  result: {stats['src_rows']:,} src + "
            f"{stats['inserted_rows']:,} inserted "
            f"= {stats['out_rows']:,} rows "
            f"({stats['out_size_mb']:.2f} MB, {elapsed:.1f}s)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
