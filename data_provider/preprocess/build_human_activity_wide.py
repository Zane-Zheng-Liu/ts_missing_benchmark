"""Build a wide-format CSV for the UCI Localization Data for Person Activity.

Source:
    dataset/localization+data+for+person+activity/ConfLongDemo_JSI.txt
        - 8 columns, no header, fields described in dataSetDescription.names
        - Each row: a single tag's (x, y, z) reading at a single instant

Output:
    dataset/forecasting/Human_Activity.csv

Wide-format design
------------------
The original file is long-ish: every row corresponds to ONE of the four
RFID tags (left/right ankle, belt, chest) reporting its 3D coordinate at
one timestamp. Tags sample asynchronously, so the natural wide layout is:

    date, sequence, activity,
    ANKLE_LEFT_x,  ANKLE_LEFT_y,  ANKLE_LEFT_z,
    ANKLE_RIGHT_x, ANKLE_RIGHT_y, ANKLE_RIGHT_z,
    BELT_x,        BELT_y,        BELT_z,
    CHEST_x,       CHEST_y,       CHEST_z

`sequence` and `activity` are kept as per-row metadata (each row is unambiguously
associated with exactly one sequence and one ground-truth activity label).

Because tags are async, every row has only 3 of the 12 numeric columns filled;
the remaining 9 are real (structural) missing values, not noise. This is a
faithful pivot that preserves the original observation pattern.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


RAW_COLUMNS = [
    "sequence",
    "tag",
    "timestamp",
    "date",
    "x",
    "y",
    "z",
    "activity",
]

TAG_NAME_MAP = {
    "010-000-024-033": "ANKLE_LEFT",
    "010-000-030-096": "ANKLE_RIGHT",
    "020-000-032-221": "BELT",
    "020-000-033-111": "CHEST",
}

TAG_ORDER = ["ANKLE_LEFT", "ANKLE_RIGHT", "BELT", "CHEST"]
AXIS_ORDER = ["x", "y", "z"]


def build_wide_table(source_path: Path) -> pd.DataFrame:
    df = pd.read_csv(source_path, header=None, names=RAW_COLUMNS)

    df["date"] = pd.to_datetime(df["date"], format="%d.%m.%Y %H:%M:%S:%f")
    df["tag"] = df["tag"].map(TAG_NAME_MAP)
    if df["tag"].isna().any():
        unknown = df.loc[df["tag"].isna()].head(3)
        raise ValueError(f"Found unknown tag IDs. Examples:\n{unknown}")

    if df.duplicated(subset=["date", "tag"]).any():
        raise ValueError("Unexpected duplicate (date, tag) pairs in source data.")

    coords = df.pivot_table(
        index="date",
        columns="tag",
        values=AXIS_ORDER,
        aggfunc="first",
    )
    coords.columns = [f"{tag}_{axis}" for axis, tag in coords.columns]
    column_order = [f"{tag}_{axis}" for tag in TAG_ORDER for axis in AXIS_ORDER]
    coords = coords.reindex(columns=column_order)

    meta = df.groupby("date")[["sequence", "activity"]].first()

    wide = meta.join(coords, how="outer").sort_index()
    wide = wide.reset_index()
    wide["date"] = wide["date"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str.slice(stop=-3)

    final_columns = ["date", "sequence", "activity", *column_order]
    return wide[final_columns]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "dataset/localization+data+for+person+activity/ConfLongDemo_JSI.txt"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/forecasting/Human_Activity.csv"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite {args.output}. Pass --overwrite to replace."
        )

    wide = build_wide_table(args.source)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(args.output, index=False)

    numeric_cols = [c for c in wide.columns if c not in ("date", "sequence", "activity")]
    nan_total = wide[numeric_cols].isna().sum().sum()
    nan_density = nan_total / (len(wide) * len(numeric_cols))

    print(f"Wrote {args.output}")
    print(f"  rows           : {len(wide):,}")
    print(f"  columns        : {wide.shape[1]} (date + 2 meta + {len(numeric_cols)} numeric)")
    print(f"  date range     : {wide['date'].iloc[0]}  ->  {wide['date'].iloc[-1]}")
    print(f"  unique sequences: {wide['sequence'].nunique()}")
    print(f"  unique activities: {wide['activity'].nunique()}")
    print(f"  numeric NaN cells: {nan_total:,} ({nan_density:.1%}; structural async)")
    print(f"  file size      : {args.output.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
