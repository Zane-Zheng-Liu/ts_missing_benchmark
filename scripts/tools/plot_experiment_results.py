from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from ts_missing_benchmark.analysis.robustness import (
    aggregate_analysis_ready_summary,
    build_imputation_dependence_table,
    build_rank_stability_tables,
    build_relative_degradation_table,
    validate_summary_schema,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot experiment results from summary.csv using matplotlib.",
    )
    parser.add_argument(
        "--input",
        default="outputs/experiment_grid/summary.csv",
        help="Path to the experiment summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory where PNG figures will be saved.",
    )
    return parser.parse_args()


def validate_input_file(input_path: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(f"Input summary file not found: {input_path}")
    if input_path.suffix.lower() != ".csv":
        raise ValueError(f"Input file must be a CSV: {input_path}")


def build_series_label(df: pd.DataFrame) -> pd.Series:
    return df.apply(
        lambda row: (
            f"{row['model_name']}|{row['imputer']}"
            if row["protocol_type"] == "fixed_imputer_forecasting"
            else str(row["model_name"])
        ),
        axis=1,
    )


def sanitize_filename_part(value: object) -> str:
    text = str(value).strip().lower()
    safe_chars = []
    for char in text:
        if char.isalnum():
            safe_chars.append(char)
        else:
            safe_chars.append("_")
    sanitized = "".join(safe_chars).strip("_")
    return sanitized or "unknown"


def build_plot_table(
    df: pd.DataFrame,
    *,
    metric: str,
    group_column: str,
) -> pd.DataFrame:
    return (
        df.groupby(["missing_ratio", group_column], dropna=False)[metric]
        .mean()
        .reset_index()
        .sort_values(["missing_ratio", group_column])
    )


def save_line_plot(
    plot_df: pd.DataFrame,
    *,
    metric: str,
    group_column: str,
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for group_value in plot_df[group_column].drop_duplicates():
        group_df = plot_df[plot_df[group_column] == group_value].sort_values("missing_ratio")
        ax.plot(
            group_df["missing_ratio"],
            group_df[metric],
            marker="o",
            label=str(group_value),
        )

    ax.set_xlabel("missing_ratio")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_split_value(row: pd.Series, columns: list[str]) -> str:
    parts = [f"{column}={row[column]}" for column in columns]
    return "__".join(parts)


def generate_split_plots(
    df: pd.DataFrame,
    *,
    metric: str,
    group_column: str,
    split_columns: list[str],
    filename_prefix: str,
    title_prefix: str,
    output_dir: Path,
) -> list[Path]:
    required_columns = [metric, group_column, "missing_ratio", *split_columns]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        print(f"Skipping {filename_prefix}: missing required columns {missing_columns}")
        return []

    saved_paths: list[Path] = []
    split_keys = df[split_columns].drop_duplicates().sort_values(split_columns)
    for _, split_row in split_keys.iterrows():
        split_mask = pd.Series(True, index=df.index)
        for column in split_columns:
            split_mask &= df[column] == split_row[column]
        split_df = df[split_mask].copy()
        if split_df.empty:
            continue
        plot_df = build_plot_table(split_df, metric=metric, group_column=group_column)
        split_value = build_split_value(split_row, split_columns)
        safe_split_value = sanitize_filename_part(split_value)
        output_path = output_dir / f"{filename_prefix}__{safe_split_value}.png"
        title = f"{title_prefix} ({split_value})"
        save_line_plot(
            plot_df,
            metric=metric,
            group_column=group_column,
            output_path=output_path,
            title=title,
        )
        saved_paths.append(output_path)
        print(f"Saved figure: {output_path}")
    return saved_paths


def _resolve_default_output_dir(input_path: Path) -> Path:
    if input_path.parent.name == "results":
        return input_path.parent.parent / "figures"
    return input_path.parent / "figures"


def run_plotting(input_path: str | Path, output_dir: str | Path | None = None) -> list[Path]:
    input_path = Path(input_path)
    output_dir_path = Path(output_dir) if output_dir is not None else _resolve_default_output_dir(input_path)

    print("===== Experiment Result Plotting =====")
    print(f"Reading summary CSV: {input_path}")

    validate_input_file(input_path)
    summary_df = pd.read_csv(input_path)
    validate_summary_schema(summary_df)

    if summary_df.empty:
        raise ValueError(f"Summary CSV is empty: {input_path}")

    output_dir_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving figures to: {output_dir_path}")

    aggregated_df = aggregate_analysis_ready_summary(summary_df)
    relative_degradation_df = build_relative_degradation_table(aggregated_df)
    imputation_dependence_df = build_imputation_dependence_table(aggregated_df)
    rank_stability_df, _ = build_rank_stability_tables(aggregated_df)

    if aggregated_df.empty:
        raise ValueError("No analysis-ready rows were available for plotting.")

    aggregated_missing_df = aggregated_df[~aggregated_df["is_clean_reference"]].copy()
    aggregated_missing_df["series_label"] = build_series_label(aggregated_missing_df)
    relative_degradation_df["series_label"] = build_series_label(relative_degradation_df)

    saved_files: list[Path] = []
    saved_files.extend(
        generate_split_plots(
            aggregated_missing_df,
            metric="forecasting_rmse",
            group_column="series_label",
            split_columns=["series_id", "protocol_type", "missing_mechanism"],
            filename_prefix="forecasting_rmse_by_missing_ratio",
            title_prefix="Forecasting RMSE vs Missing Ratio",
            output_dir=output_dir_path,
        )
    )
    if not relative_degradation_df.empty:
        saved_files.extend(
            generate_split_plots(
                relative_degradation_df,
                metric="relative_degradation_forecasting_rmse",
                group_column="series_label",
                split_columns=["series_id", "protocol_type", "missing_mechanism"],
                filename_prefix="relative_degradation_rmse_by_missing_ratio",
                title_prefix="Relative Degradation (RMSE) vs Missing Ratio",
                output_dir=output_dir_path,
            )
        )
    if not imputation_dependence_df.empty:
        saved_files.extend(
            generate_split_plots(
                imputation_dependence_df,
                metric="forecasting_rmse_range",
                group_column="model_name",
                split_columns=["series_id", "missing_mechanism"],
                filename_prefix="imputation_dependence_rmse_range",
                title_prefix="Imputation Dependence (RMSE Range) vs Missing Ratio",
                output_dir=output_dir_path,
            )
        )
    rank_stability_rmse_df = rank_stability_df[
        rank_stability_df.get("ranking_metric", "") == "forecasting_rmse"
    ].copy()
    if not rank_stability_rmse_df.empty:
        saved_files.extend(
            generate_split_plots(
                rank_stability_rmse_df,
                metric="spearman_rank_correlation",
                group_column="imputer",
                split_columns=["series_id", "protocol_type", "missing_mechanism"],
                filename_prefix="rank_stability_rmse",
                title_prefix="Rank Stability (RMSE) vs Missing Ratio",
                output_dir=output_dir_path,
            )
        )

    if not saved_files:
        raise ValueError("No figures were generated because all plot requirements were missing.")

    print(f"Plotting complete. Generated {len(saved_files)} figure(s).")
    return saved_files


def main() -> None:
    args = parse_args()
    run_plotting(args.input, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
