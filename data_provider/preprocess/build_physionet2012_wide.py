"""Build a wide-format CSV for PhysioNet/CinC Challenge 2012 set-a.

Source layout (already downloaded):
    dataset/PhysioNet/2012/set-a/<RecordID>.txt   (4,000 patients)
    dataset/PhysioNet/2012/Outcomes-a.txt          (per-patient labels)

Each patient file is in long format ``Time, Parameter, Value`` covering the
first 48 hours of ICU admission. ``Time`` is ``HH:MM`` relative to admission.
``-1`` is used by PhysioNet as a missing-value sentinel for demographic
descriptors.

This script flattens the dataset into a single wide CSV, in the same spirit
as the other ``dataset/forecasting/*.csv`` files but with a composite
(``RecordID``, ``hour``) key instead of a real datetime axis (PhysioNet does
not provide absolute timestamps).

Output schema
-------------
- ``RecordID``           int64
- ``hour``               int (0..47)
- 5 outcome labels       broadcast across the 48 hourly rows of each patient
- 4 static descriptors   ``Age``, ``Gender``, ``Height``, ``ICUType``
- 37 time-varying params hourly mean of all observations of that parameter

Static descriptor values of ``-1`` and ``Weight`` values of ``-1`` are
converted to NaN per the PhysioNet README. Other parameters are left as-is.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd


STATIC_PARAMS = ["Age", "Gender", "Height", "ICUType"]
HOURS_PER_PATIENT = 48
MISSING_SENTINEL_PARAMS = {"Age", "Gender", "Height", "ICUType", "Weight"}


def _load_patient_long(set_a: Path) -> pd.DataFrame:
    """Read all 4,000 patient files into a single long DataFrame."""
    files = sorted(set_a.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No patient files found under {set_a}")

    frames: list[pd.DataFrame] = []
    for fp in files:
        df = pd.read_csv(fp)
        df["RecordID"] = int(fp.stem)
        frames.append(df)

    long_df = pd.concat(frames, ignore_index=True)
    long_df.loc[
        long_df["Parameter"].isin(MISSING_SENTINEL_PARAMS) & (long_df["Value"] == -1),
        "Value",
    ] = np.nan

    hh, mm = long_df["Time"].str.split(":", expand=True).astype(int).T.values
    minutes = hh * 60 + mm
    long_df["hour"] = np.minimum(minutes // 60, HOURS_PER_PATIENT - 1)
    return long_df


def _build_static_table(long_df: pd.DataFrame) -> pd.DataFrame:
    """One row per RecordID with the 4 static descriptors."""
    static_rows = long_df[long_df["Parameter"].isin(STATIC_PARAMS)]
    static_wide = (
        static_rows.pivot_table(
            index="RecordID",
            columns="Parameter",
            values="Value",
            aggfunc="first",
        )
        .reindex(columns=STATIC_PARAMS)
    )
    static_wide.columns.name = None
    return static_wide


def _build_timevarying_table(long_df: pd.DataFrame) -> pd.DataFrame:
    """Hourly mean of every time-varying parameter per (RecordID, hour)."""
    drop = set(STATIC_PARAMS) | {"RecordID"}
    tv = long_df[~long_df["Parameter"].isin(drop)]
    tv_wide = tv.pivot_table(
        index=["RecordID", "hour"],
        columns="Parameter",
        values="Value",
        aggfunc="mean",
    )
    tv_wide.columns.name = None
    return tv_wide


def _build_outcomes_table(outcomes_path: Path) -> pd.DataFrame:
    out = pd.read_csv(outcomes_path)
    out = out.rename(
        columns={
            "SAPS-I": "SAPS_I",
            "In-hospital_death": "In_hospital_death",
        }
    )
    return out.set_index("RecordID")


def build_wide_table(set_a_dir: Path, outcomes_path: Path) -> pd.DataFrame:
    long_df = _load_patient_long(set_a_dir)

    static = _build_static_table(long_df)
    timevarying = _build_timevarying_table(long_df)
    outcomes = _build_outcomes_table(outcomes_path)

    record_ids = sorted(long_df["RecordID"].unique())
    grid = pd.MultiIndex.from_product(
        [record_ids, range(HOURS_PER_PATIENT)],
        names=["RecordID", "hour"],
    )

    timevarying = timevarying.reindex(grid)

    wide = timevarying.reset_index()
    wide = wide.merge(outcomes, on="RecordID", how="left")
    wide = wide.merge(static, on="RecordID", how="left")

    outcome_cols = [
        "In_hospital_death",
        "SAPS_I",
        "SOFA",
        "Length_of_stay",
        "Survival",
    ]
    timevarying_cols = sorted(c for c in timevarying.columns)
    final_columns = (
        ["RecordID", "hour"]
        + outcome_cols
        + STATIC_PARAMS
        + timevarying_cols
    )
    wide = wide[final_columns].sort_values(["RecordID", "hour"]).reset_index(drop=True)
    return wide


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--set-a",
        type=Path,
        default=Path("dataset/PhysioNet/2012/set-a"),
    )
    parser.add_argument(
        "--outcomes",
        type=Path,
        default=Path("dataset/PhysioNet/2012/Outcomes-a.txt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/forecasting/PhysioNet2012.csv"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite {args.output}. Pass --overwrite to replace."
        )

    t0 = time.perf_counter()
    wide = build_wide_table(args.set_a, args.outcomes)
    build_elapsed = time.perf_counter() - t0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(args.output, index=False)

    numeric_feature_cols = [
        c
        for c in wide.columns
        if c not in {"RecordID", "hour", "In_hospital_death", "SAPS_I", "SOFA",
                     "Length_of_stay", "Survival"}
    ]
    nan_cells = wide[numeric_feature_cols].isna().sum().sum()
    nan_density = nan_cells / (len(wide) * len(numeric_feature_cols))
    timevarying_count = len(numeric_feature_cols) - len(STATIC_PARAMS)

    print(f"Wrote {args.output}")
    print(f"  rows                    : {len(wide):,}  (= {wide['RecordID'].nunique():,} patients x {HOURS_PER_PATIENT} hours)")
    print(f"  columns                 : {wide.shape[1]} (RecordID + hour + 5 outcomes + 4 static + {timevarying_count} time-varying)")
    print(f"  patients                : {wide['RecordID'].nunique():,}")
    print(f"  in-hospital death rate  : {wide.drop_duplicates('RecordID')['In_hospital_death'].mean():.2%}")
    print(f"  numeric NaN cells       : {nan_cells:,}  ({nan_density:.1%})")
    print(f"  build time              : {build_elapsed:.1f}s")
    print(f"  file size               : {args.output.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
