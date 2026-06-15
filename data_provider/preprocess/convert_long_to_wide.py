"""Convert long-format forecasting CSVs into wide-format CSVs.

The repository ships several datasets in long format with columns
``date, data, cols``. This script pivots them so that each unique value of
``cols`` becomes its own column, producing a standard wide table with a
single ``date`` column followed by one column per series.

By default the wide outputs are written next to the source file with a
``_wide.csv`` suffix (e.g. ``Solar.csv`` -> ``Solar_wide.csv``) so the
original long-format files are preserved.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd


DEFAULT_DATASETS = ["Solar", "NN5", "Covid-19"]


def convert_long_to_wide(
    source_path: Path,
    output_path: Path,
    *,
    time_col: str = "date",
    value_col: str = "data",
    series_col: str = "cols",
    overwrite: bool = False,
) -> tuple[int, int]:
    """Pivot a single long-format CSV into wide format.

    Returns a ``(rows, columns)`` tuple describing the wide table that was
    written (excluding the ``date`` column from the column count).
    """
    if not source_path.is_file():
        raise FileNotFoundError(f"Source file not found: {source_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {output_path}. "
            "Pass --overwrite to replace it."
        )

    df = pd.read_csv(source_path)

    missing = {time_col, value_col, series_col} - set(df.columns)
    if missing:
        raise ValueError(
            f"{source_path.name} is not in expected long format. "
            f"Missing columns: {sorted(missing)}. Found: {df.columns.tolist()}"
        )

    duplicate_mask = df.duplicated(subset=[time_col, series_col], keep=False)
    if duplicate_mask.any():
        examples = (
            df.loc[duplicate_mask, [time_col, series_col]]
            .head(5)
            .to_dict(orient="records")
        )
        raise ValueError(
            f"{source_path.name} contains duplicate (date, series) pairs and "
            f"cannot be pivoted unambiguously. Examples: {examples}"
        )

    wide = df.pivot(index=time_col, columns=series_col, values=value_col)
    wide.columns.name = None
    wide = wide.sort_index()
    wide = wide.reset_index()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wide.to_csv(output_path, index=False)

    return len(wide), wide.shape[1] - 1


def _resolve_paths(
    name: str, dataset_dir: Path, output_dir: Path | None, suffix: str
) -> tuple[Path, Path]:
    source = dataset_dir / f"{name}.csv"
    target_dir = output_dir if output_dir is not None else dataset_dir
    if output_dir is None:
        target_name = f"{name}{suffix}.csv"
    else:
        target_name = f"{name}.csv"
    return source, target_dir / target_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset/forecasting"),
        help="Directory containing the long-format CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write the wide CSVs into. When omitted, files are "
            "written next to the sources with a configurable suffix."
        ),
    )
    parser.add_argument(
        "--suffix",
        default="_wide",
        help=(
            "Suffix appended to the source filename when --output-dir is not "
            "set. Ignored when --output-dir is provided."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Dataset basenames to convert (without the .csv extension).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing wide CSVs if they already exist.",
    )
    args = parser.parse_args(argv)

    dataset_dir: Path = args.dataset_dir.resolve()
    output_dir: Path | None = (
        args.output_dir.resolve() if args.output_dir is not None else None
    )

    failures: list[str] = []
    for name in args.datasets:
        source, target = _resolve_paths(name, dataset_dir, output_dir, args.suffix)
        print(f"[{name}] {source} -> {target}")
        start = time.perf_counter()
        try:
            rows, cols = convert_long_to_wide(
                source,
                target,
                overwrite=args.overwrite,
            )
        except (FileNotFoundError, FileExistsError, ValueError) as exc:
            print(f"  FAILED: {exc}")
            failures.append(name)
            continue
        elapsed = time.perf_counter() - start
        print(
            f"  OK   rows={rows:,} series={cols:,} "
            f"elapsed={elapsed:.2f}s size={target.stat().st_size / 1e6:.2f} MB"
        )

    if failures:
        print(f"\nCompleted with failures: {failures}", file=sys.stderr)
        return 1
    print("\nAll conversions succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
