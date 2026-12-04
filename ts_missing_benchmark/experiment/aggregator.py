from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ts_missing_benchmark.analysis.robustness import filter_summary_for_benchmark_analysis

SEED_SUMMARY_METRICS = [
    "forecasting_mae",
    "forecasting_rmse",
    "forecasting_mape",
    "imputation_masked_mae",
    "imputation_masked_rmse",
]

SUMMARY_METRIC_COLUMNS = {
    "imputation_masked_mae",
    "imputation_masked_rmse",
    "forecasting_mae",
    "forecasting_mse",
    "forecasting_rmse",
    "forecasting_mape",
}


def save_jsonl(results: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def flatten_result(result: dict) -> dict:
    missingness = result.get("missingness", {})
    missingness_config = missingness.get("config", {})
    imputation = result.get("imputation", {})
    forecasting = result.get("forecasting", {})
    timing = result.get("timing", {})
    imputation_masked_mae = imputation.get("masked_mae")
    imputation_masked_rmse = imputation.get("masked_rmse")
    flat = {
        "seed": result.get("seed"),
        "dataset_path": result.get("dataset_path"),
        "dataset_name": result.get("dataset_name"),
        "mode": result.get("mode"),
        "series_id": result.get("series_id"),
        "run_profile": result.get("run_profile"),
        "train_length": result.get("train_length"),
        "val_length": result.get("val_length"),
        "test_length": result.get("test_length"),
        "dropped_target_windows_due_to_raw_missing": result.get(
            "dropped_target_windows_due_to_raw_missing",
            0,
        ),
        "evaluated_window_count": result.get("evaluated_window_count"),
        "missing_mechanism": result.get("missing_mechanism"),
        "missing_ratio": result.get("missing_ratio"),
        "is_clean_reference": result.get("is_clean_reference"),
        "missing_protocol_version": missingness.get("protocol_version"),
        "missing_apply_to": missingness_config.get("apply_to"),
        "missing_derived_seed": missingness.get("derived_seed"),
        "missing_audit_signature": missingness.get("audit_signature"),
        "missing_injected_count": missingness.get("injected_missing_count"),
        "missing_original_count": missingness.get("original_missing_count"),
        "missing_combined_count": missingness.get("combined_missing_count"),
        "imputer": result.get("imputer"),
        "model_name": result.get("model_name"),
        "protocol_type": result.get("protocol_type"),
        "lookback": result.get("lookback"),
        "horizon": result.get("horizon"),
        "run_status": result.get("run_status", "success"),
        "is_runnable": result.get("is_runnable", True),
        "is_placeholder_model": result.get("is_placeholder_model", False),
        "error_type": result.get("error_type"),
        "error_message": result.get("error_message"),
        "timing_data_loading_sec": timing.get("data_loading_sec"),
        "timing_preprocessing_sec": timing.get("preprocessing_sec"),
        "timing_forecasting_sec": timing.get("forecasting_sec"),
        "timing_total_experiment_sec": timing.get("total_experiment_sec"),
        "imputation_masked_mae": (
            float("nan") if imputation_masked_mae is None else imputation_masked_mae
        ),
        "imputation_masked_rmse": (
            float("nan") if imputation_masked_rmse is None else imputation_masked_rmse
        ),
        "forecasting_mae": forecasting.get("mae", float("nan")),
        "forecasting_mse": forecasting.get("mse", float("nan")),
        "forecasting_rmse": forecasting.get("rmse", float("nan")),
        "forecasting_mape": forecasting.get("mape", float("nan")),
        "forecasting_mape_is_valid": forecasting.get("mape_is_valid", False),
    }
    return flat


def save_summary_csv(results: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [flatten_result(r) for r in results]
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")


def aggregate_summary_over_seeds(
    summary_df: pd.DataFrame,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    summary_df = filter_summary_for_benchmark_analysis(summary_df)
    if summary_df.empty:
        return summary_df.copy()

    if "seed" not in summary_df.columns:
        raise ValueError("summary_df must contain a seed column.")

    metrics = metrics or SEED_SUMMARY_METRICS
    missing_metrics = [metric for metric in metrics if metric not in summary_df.columns]
    if missing_metrics:
        raise ValueError(f"summary_df is missing metrics: {missing_metrics}")

    group_columns = [
        column
        for column in summary_df.columns
        if column not in {"seed", *SUMMARY_METRIC_COLUMNS}
    ]

    aggregated_df = (
        summary_df.groupby(group_columns, dropna=False)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    aggregated_df.columns = [
        "_".join(part for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in aggregated_df.columns
    ]
    return aggregated_df


def save_seed_aggregated_summary_csv(
    summary_df: pd.DataFrame,
    output_path: str | Path,
    metrics: list[str] | None = None,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    aggregated_df = aggregate_summary_over_seeds(summary_df, metrics=metrics)
    aggregated_df.to_csv(output_path, index=False, encoding="utf-8-sig")