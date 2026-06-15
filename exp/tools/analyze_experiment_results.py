from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from ts_missing_benchmark.analysis.robustness import (
    aggregate_analysis_ready_summary,
    build_execution_status_table,
    build_grouped_metric_table,
    build_imputation_dependence_table,
    build_missing_sensitivity_table,
    build_rank_stability_tables,
    build_relative_degradation_table,
    save_table,
    validate_summary_schema,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze experiment summary results and save grouped forecasting tables.",
    )
    parser.add_argument(
        "--input",
        default="outputs/experiment_grid/summary.csv",
        help="Path to the experiment summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where analysis CSV files will be saved.",
    )
    return parser.parse_args()


def validate_input_file(input_path: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input summary file not found: {input_path}")

    if input_path.suffix.lower() != ".csv":
        raise ValueError(f"Input file must be a CSV: {input_path}")


def validate_metric_columns(df: pd.DataFrame) -> None:
    validate_summary_schema(df)


def _resolve_default_output_dir(input_path: Path) -> Path:
    if input_path.parent.name == "results":
        return input_path.parent.parent / "analysis"
    return input_path.parent / "analysis"


def run_analysis(input_path: str | Path, output_dir: str | Path | None = None) -> list[Path]:
    input_path = Path(input_path)
    output_dir_path = Path(output_dir) if output_dir is not None else _resolve_default_output_dir(input_path)

    print("===== Experiment Result Analysis =====")
    print(f"Reading summary CSV: {input_path}")

    validate_input_file(input_path)
    summary_df = pd.read_csv(input_path)

    if summary_df.empty:
        raise ValueError(f"Summary CSV is empty: {input_path}")

    validate_metric_columns(summary_df)

    output_dir_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving analysis tables to: {output_dir_path}")

    generated_files: list[Path] = []

    execution_status_df = build_execution_status_table(summary_df)
    aggregated_df = aggregate_analysis_ready_summary(summary_df)
    relative_degradation_df = build_relative_degradation_table(aggregated_df)
    imputation_dependence_df = build_imputation_dependence_table(aggregated_df)
    missing_sensitivity_df = build_missing_sensitivity_table(relative_degradation_df)
    rank_stability_df, rank_shift_df = build_rank_stability_tables(aggregated_df)

    table_specs = [
        ("execution_status.csv", execution_status_df),
        ("analysis_ready_summary.csv", aggregated_df),
        (
            "clean_reference_summary.csv",
            aggregated_df[aggregated_df.get("is_clean_reference", False)].copy(),
        ),
        ("relative_degradation.csv", relative_degradation_df),
        ("imputation_dependence.csv", imputation_dependence_df),
        ("missing_sensitivity.csv", missing_sensitivity_df),
        ("rank_stability.csv", rank_stability_df),
        ("rank_shift_by_model.csv", rank_shift_df),
        ("by_model.csv", build_grouped_metric_table(aggregated_df, ["model_name"])),
        ("by_imputer.csv", build_grouped_metric_table(aggregated_df, ["imputer"])),
        (
            "by_missing_ratio.csv",
            build_grouped_metric_table(aggregated_df, ["missing_ratio"]),
        ),
        ("by_series.csv", build_grouped_metric_table(aggregated_df, ["series_id"])),
        (
            "by_model_imputer_ratio.csv",
            build_grouped_metric_table(
                aggregated_df,
                ["model_name", "imputer", "missing_ratio"],
            ),
        ),
    ]

    for filename, table_df in table_specs:
        if table_df.empty:
            print(f"Skipping {filename}: no rows available")
            continue
        output_path = output_dir_path / filename
        save_table(table_df, output_path)
        generated_files.append(output_path)
        print(f"Saved {filename} with {len(table_df)} rows")

    if not generated_files:
        raise ValueError(
            "No analysis files were generated because all requested grouping columns were missing."
        )

    print("Analysis complete.")
    return generated_files


def main() -> None:
    args = parse_args()
    run_analysis(args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
