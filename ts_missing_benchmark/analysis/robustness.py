from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FORECASTING_METRICS = [
    "forecasting_mae",
    "forecasting_mse",
    "forecasting_rmse",
    "forecasting_mape",
]
RANKING_METRICS = [
    "forecasting_mae",
    "forecasting_rmse",
]
ANALYSIS_GROUP_COLUMNS = [
    "dataset_path",
    "mode",
    "series_id",
    "protocol_type",
    "imputer",
    "model_name",
    "lookback",
    "horizon",
    "missing_mechanism",
    "missing_ratio",
    "is_clean_reference",
]


def validate_summary_schema(df: pd.DataFrame) -> None:
    required_columns = [
        "seed",
        "dataset_path",
        "series_id",
        "model_name",
        "protocol_type",
        "imputer",
        "missing_mechanism",
        "missing_ratio",
        "lookback",
        "horizon",
        "forecasting_mae",
        "forecasting_rmse",
    ]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Summary CSV is missing required columns: {missing_columns}")


def normalize_summary_schema(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    defaults = {
        "run_status": "success",
        "is_runnable": True,
        "is_placeholder_model": False,
        "is_clean_reference": False,
        "error_type": pd.NA,
        "error_message": pd.NA,
        "forecasting_mape_is_valid": False,
    }
    for column, default_value in defaults.items():
        if column not in normalized.columns:
            if column == "is_clean_reference":
                normalized[column] = normalized.get("missing_ratio", 0.0).astype(float).eq(0.0)
            elif column == "forecasting_mape_is_valid" and "forecasting_mape" in normalized.columns:
                normalized[column] = normalized["forecasting_mape"].notna()
            else:
                normalized[column] = default_value

    normalized["is_clean_reference"] = normalized["is_clean_reference"].astype(bool)
    normalized["is_runnable"] = normalized["is_runnable"].astype(bool)
    normalized["is_placeholder_model"] = normalized["is_placeholder_model"].astype(bool)
    normalized["run_status"] = normalized["run_status"].astype(str)
    return normalized


def filter_summary_for_benchmark_analysis(df: pd.DataFrame) -> pd.DataFrame:
    normalized = normalize_summary_schema(df)
    return normalized[
        (normalized["run_status"] == "success")
        & normalized["is_runnable"]
        & ~normalized["is_placeholder_model"]
    ].copy()


def aggregate_analysis_ready_summary(df: pd.DataFrame) -> pd.DataFrame:
    analysis_df = filter_summary_for_benchmark_analysis(df)
    if analysis_df.empty:
        return analysis_df

    group_columns = [
        column
        for column in ANALYSIS_GROUP_COLUMNS
        if column in analysis_df.columns
    ]

    aggregated_df = (
        analysis_df.groupby(group_columns, dropna=False)
        .agg(
            seed_count=("seed", "nunique"),
            run_count=("seed", "size"),
            forecasting_mae=("forecasting_mae", "mean"),
            forecasting_mse=("forecasting_mse", "mean"),
            forecasting_rmse=("forecasting_rmse", "mean"),
            forecasting_mape=("forecasting_mape", "mean"),
            forecasting_mape_valid_count=("forecasting_mape_is_valid", "sum"),
            imputation_masked_mae=("imputation_masked_mae", "mean"),
            imputation_masked_rmse=("imputation_masked_rmse", "mean"),
            train_length=("train_length", "first"),
            val_length=("val_length", "first"),
            test_length=("test_length", "first"),
            evaluated_window_count=("evaluated_window_count", "mean"),
            dropped_target_windows_due_to_raw_missing=(
                "dropped_target_windows_due_to_raw_missing",
                "mean",
            ),
        )
        .reset_index()
    )
    aggregated_df["forecasting_mape_is_valid"] = (
        aggregated_df["forecasting_mape_valid_count"] == aggregated_df["run_count"]
    )
    return aggregated_df


def build_execution_status_table(df: pd.DataFrame) -> pd.DataFrame:
    normalized = normalize_summary_schema(df)
    group_columns = [
        "dataset_path",
        "series_id",
        "protocol_type",
        "model_name",
        "imputer",
    ]
    available_group_columns = [
        column for column in group_columns if column in normalized.columns
    ]

    records: list[dict] = []
    for group_key, group_df in normalized.groupby(available_group_columns, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        record = dict(zip(available_group_columns, group_key))
        record.update(
            {
                "run_count": int(len(group_df)),
                "success_count": int((group_df["run_status"] == "success").sum()),
                "failure_count": int((group_df["run_status"] != "success").sum()),
                "is_placeholder_model": bool(group_df["is_placeholder_model"].any()),
                "all_runs_runnable": bool(group_df["is_runnable"].all()),
            }
        )
        failed_errors = group_df.loc[
            group_df["run_status"] != "success", "error_type"
        ].dropna()
        if failed_errors.empty:
            record["failure_error_types"] = ""
        else:
            record["failure_error_types"] = ",".join(sorted(set(failed_errors.astype(str))))
        records.append(record)

    return pd.DataFrame(records).sort_values(available_group_columns).reset_index(drop=True)


def build_grouped_metric_table(
    df: pd.DataFrame,
    group_columns: list[str],
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    metrics = metrics or ["forecasting_mae", "forecasting_rmse", "forecasting_mape"]
    present_group_columns = [column for column in group_columns if column in df.columns]
    return (
        df.groupby(present_group_columns, dropna=False)[metrics]
        .mean()
        .reset_index()
        .sort_values(present_group_columns)
    )


def build_relative_degradation_table(aggregated_df: pd.DataFrame) -> pd.DataFrame:
    if aggregated_df.empty:
        return aggregated_df.copy()

    baseline_columns = [
        "dataset_path",
        "mode",
        "series_id",
        "protocol_type",
        "imputer",
        "model_name",
        "lookback",
        "horizon",
    ]
    clean_df = aggregated_df[aggregated_df["is_clean_reference"]].copy()
    clean_df = clean_df.rename(
        columns={
            "forecasting_mae": "clean_forecasting_mae",
            "forecasting_mse": "clean_forecasting_mse",
            "forecasting_rmse": "clean_forecasting_rmse",
            "forecasting_mape": "clean_forecasting_mape",
            "forecasting_mape_is_valid": "clean_forecasting_mape_is_valid",
        }
    )
    missing_df = aggregated_df[~aggregated_df["is_clean_reference"]].copy()
    merged = missing_df.merge(
        clean_df[
            baseline_columns
            + [
                "clean_forecasting_mae",
                "clean_forecasting_mse",
                "clean_forecasting_rmse",
                "clean_forecasting_mape",
                "clean_forecasting_mape_is_valid",
            ]
        ],
        on=baseline_columns,
        how="left",
    )

    for metric in ["forecasting_mae", "forecasting_mse", "forecasting_rmse", "forecasting_mape"]:
        clean_metric = f"clean_{metric}"
        rd_column = f"relative_degradation_{metric}"
        merged[rd_column] = np.where(
            merged[clean_metric].notna() & (merged[clean_metric] != 0.0),
            (merged[metric] - merged[clean_metric]) / merged[clean_metric],
            np.nan,
        )
    return merged


def build_imputation_dependence_table(aggregated_df: pd.DataFrame) -> pd.DataFrame:
    protocol_df = aggregated_df[
        (aggregated_df["protocol_type"] == "fixed_imputer_forecasting")
        & ~aggregated_df["is_clean_reference"]
    ].copy()
    if protocol_df.empty:
        return pd.DataFrame()

    group_columns = [
        "dataset_path",
        "mode",
        "series_id",
        "protocol_type",
        "model_name",
        "lookback",
        "horizon",
        "missing_mechanism",
        "missing_ratio",
    ]
    dependence_df = (
        protocol_df.groupby(group_columns, dropna=False)
        .agg(
            imputer_count=("imputer", "nunique"),
            forecasting_mae_mean=("forecasting_mae", "mean"),
            forecasting_mae_std=("forecasting_mae", lambda s: float(np.std(s.to_numpy(), ddof=0))),
            forecasting_mae_min=("forecasting_mae", "min"),
            forecasting_mae_max=("forecasting_mae", "max"),
            forecasting_rmse_mean=("forecasting_rmse", "mean"),
            forecasting_rmse_std=(
                "forecasting_rmse",
                lambda s: float(np.std(s.to_numpy(), ddof=0)),
            ),
            forecasting_rmse_min=("forecasting_rmse", "min"),
            forecasting_rmse_max=("forecasting_rmse", "max"),
            forecasting_mape_mean=("forecasting_mape", "mean"),
            forecasting_mape_std=(
                "forecasting_mape",
                lambda s: float(np.nanstd(s.to_numpy(dtype=float), ddof=0)),
            ),
            forecasting_mape_min=("forecasting_mape", "min"),
            forecasting_mape_max=("forecasting_mape", "max"),
        )
        .reset_index()
    )
    dependence_df["forecasting_mae_range"] = (
        dependence_df["forecasting_mae_max"] - dependence_df["forecasting_mae_min"]
    )
    dependence_df["forecasting_rmse_range"] = (
        dependence_df["forecasting_rmse_max"] - dependence_df["forecasting_rmse_min"]
    )
    dependence_df["forecasting_mape_range"] = (
        dependence_df["forecasting_mape_max"] - dependence_df["forecasting_mape_min"]
    )
    return dependence_df


def _compute_metric_slope(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return float(np.polyfit(x, y, deg=1)[0])


def build_missing_sensitivity_table(relative_df: pd.DataFrame) -> pd.DataFrame:
    if relative_df.empty:
        return pd.DataFrame()

    group_columns = [
        "dataset_path",
        "mode",
        "series_id",
        "protocol_type",
        "imputer",
        "model_name",
        "lookback",
        "horizon",
        "missing_mechanism",
    ]
    records: list[dict] = []
    for group_key, group_df in relative_df.groupby(group_columns, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        ordered = group_df.sort_values("missing_ratio")
        x = ordered["missing_ratio"].to_numpy(dtype=float)
        record = dict(zip(group_columns, group_key))
        record.update(
            {
                "ratio_count": int(len(ordered)),
                "min_missing_ratio": float(np.min(x)),
                "max_missing_ratio": float(np.max(x)),
                "forecasting_mae_slope_per_ratio": _compute_metric_slope(
                    x,
                    ordered["forecasting_mae"].to_numpy(dtype=float),
                ),
                "forecasting_rmse_slope_per_ratio": _compute_metric_slope(
                    x,
                    ordered["forecasting_rmse"].to_numpy(dtype=float),
                ),
                "relative_degradation_mae_slope_per_ratio": _compute_metric_slope(
                    x,
                    ordered["relative_degradation_forecasting_mae"].to_numpy(dtype=float),
                ),
                "relative_degradation_rmse_slope_per_ratio": _compute_metric_slope(
                    x,
                    ordered["relative_degradation_forecasting_rmse"].to_numpy(dtype=float),
                ),
                "max_relative_degradation_forecasting_rmse": float(
                    ordered["relative_degradation_forecasting_rmse"].max()
                ),
            }
        )
        records.append(record)

    return pd.DataFrame(records).sort_values(group_columns).reset_index(drop=True)


def _build_rank_table(df: pd.DataFrame, metric: str, rank_column: str) -> pd.DataFrame:
    ranked = df.copy()
    ranked[rank_column] = ranked.groupby(
        [
            "dataset_path",
            "mode",
            "series_id",
            "protocol_type",
            "imputer",
            "lookback",
            "horizon",
        ],
        dropna=False,
    )[metric].rank(method="dense", ascending=True)
    return ranked


def build_rank_stability_tables(
    aggregated_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if aggregated_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    baseline_columns = [
        "dataset_path",
        "mode",
        "series_id",
        "protocol_type",
        "imputer",
        "lookback",
        "horizon",
        "model_name",
    ]

    setting_records: list[dict] = []
    model_records: list[dict] = []

    for ranking_metric in RANKING_METRICS:
        clean_ranked = _build_rank_table(
            aggregated_df[aggregated_df["is_clean_reference"]],
            ranking_metric,
            "clean_rank",
        )
        missing_ranked = _build_rank_table(
            aggregated_df[~aggregated_df["is_clean_reference"]],
            ranking_metric,
            "missing_rank",
        )
        merged = missing_ranked.merge(
            clean_ranked[baseline_columns + ["clean_rank", ranking_metric]].rename(
                columns={ranking_metric: f"clean_{ranking_metric}"}
            ),
            on=baseline_columns,
            how="left",
        )
        if merged.empty:
            continue

        merged["rank_shift"] = merged["missing_rank"] - merged["clean_rank"]
        merged["ranking_metric"] = ranking_metric

        model_records.append(
            merged[
                [
                    "dataset_path",
                    "mode",
                    "series_id",
                    "protocol_type",
                    "imputer",
                    "lookback",
                    "horizon",
                    "missing_mechanism",
                    "missing_ratio",
                    "model_name",
                    "ranking_metric",
                    "clean_rank",
                    "missing_rank",
                    "rank_shift",
                    ranking_metric,
                    f"clean_{ranking_metric}",
                ]
            ]
        )

        setting_columns = [
            "dataset_path",
            "mode",
            "series_id",
            "protocol_type",
            "imputer",
            "lookback",
            "horizon",
            "missing_mechanism",
            "missing_ratio",
            "ranking_metric",
        ]
        for setting_key, setting_df in merged.groupby(setting_columns, dropna=False):
            if not isinstance(setting_key, tuple):
                setting_key = (setting_key,)
            record = dict(zip(setting_columns, setting_key))
            clean_ranks = setting_df["clean_rank"].to_numpy(dtype=float)
            missing_ranks = setting_df["missing_rank"].to_numpy(dtype=float)
            if len(setting_df) >= 2:
                spearman_rank_correlation = float(
                    pd.Series(clean_ranks).corr(pd.Series(missing_ranks), method="spearman")
                )
            else:
                spearman_rank_correlation = float("nan")
            top1_clean = setting_df.sort_values("clean_rank").iloc[0]["model_name"]
            top1_missing = setting_df.sort_values("missing_rank").iloc[0]["model_name"]
            record.update(
                {
                    "model_count": int(len(setting_df)),
                    "spearman_rank_correlation": spearman_rank_correlation,
                    "top1_clean_model": top1_clean,
                    "top1_missing_model": top1_missing,
                    "top1_changed": bool(top1_clean != top1_missing),
                }
            )
            setting_records.append(record)

    setting_df = pd.DataFrame(setting_records)
    model_df = pd.concat(model_records, ignore_index=True) if model_records else pd.DataFrame()
    return setting_df, model_df


def save_table(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
