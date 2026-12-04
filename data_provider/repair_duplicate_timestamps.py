"""Deduplicate forecasting CSVs that contain duplicated ``date`` timestamps.

Default target: all weather*.csv under preprocess_missing/. Keeps the first
occurrence of each timestamp so row order stays chronological.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_provider.time_axis import drop_duplicate_timestamps

DEFAULT_ROOT = REPO_ROOT / "dataset" / "forecasting" / "preprocess_missing"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--glob", default="**/weather*.csv")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paths = sorted(args.root.glob(args.glob))
    if not paths:
        raise SystemExit(f"No files matched {args.root}/{args.glob}")

    fixed = 0
    skipped = 0
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        if "date" not in df.columns:
            skipped += 1
            continue
        cleaned, removed = drop_duplicate_timestamps(df, time_col="date", keep="first")
        if removed <= 0:
            skipped += 1
            continue
        print(f"FIX {path.relative_to(REPO_ROOT)} rows={len(df)}->{len(cleaned)} removed={removed}")
        if not args.dry_run:
            tmp = path.with_suffix(path.suffix + ".tmp")
            cleaned.to_csv(tmp, index=False)
            tmp.replace(path)
        fixed += 1

    print(f"done fixed={fixed} skipped={skipped} dry_run={args.dry_run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
