from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ts_missing_benchmark.analysis.robustness import (  # noqa: E402
    aggregate_analysis_ready_summary,
    build_imputation_dependence_table,
    build_rank_stability_tables,
    build_relative_degradation_table,
)
from ts_missing_benchmark.evaluation.metrics import mape, mape_is_valid  # noqa: E402


class AnalysisRobustnessTests(unittest.TestCase):
    def test_mape_invalid_when_targets_contain_zero(self) -> None:
        y_true = np.array([[0.0, 1.0]])
        y_pred = np.array([[1.0, 1.0]])

        self.assertFalse(mape_is_valid(y_true))
        self.assertTrue(np.isnan(mape(y_true, y_pred)))

    def test_aggregate_analysis_ready_filters_failed_and_placeholder_rows(self) -> None:
        summary_df = pd.DataFrame(
            [
                {
                    "seed": 1,
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "last_value",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.0,
                    "is_clean_reference": True,
                    "run_status": "success",
                    "is_runnable": True,
                    "is_placeholder_model": False,
                    "forecasting_mae": 1.0,
                    "forecasting_mse": 1.0,
                    "forecasting_rmse": 1.0,
                    "forecasting_mape": 10.0,
                    "forecasting_mape_is_valid": True,
                    "imputation_masked_mae": 0.0,
                    "imputation_masked_rmse": 0.0,
                    "train_length": 10,
                    "val_length": 2,
                    "test_length": 4,
                    "evaluated_window_count": 1,
                    "dropped_target_windows_due_to_raw_missing": 0,
                },
                {
                    "seed": 1,
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "placeholder_model",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.1,
                    "is_clean_reference": False,
                    "run_status": "failed",
                    "is_runnable": False,
                    "is_placeholder_model": True,
                    "forecasting_mae": np.nan,
                    "forecasting_mse": np.nan,
                    "forecasting_rmse": np.nan,
                    "forecasting_mape": np.nan,
                    "forecasting_mape_is_valid": False,
                    "imputation_masked_mae": np.nan,
                    "imputation_masked_rmse": np.nan,
                    "train_length": 10,
                    "val_length": 2,
                    "test_length": 4,
                    "evaluated_window_count": 1,
                    "dropped_target_windows_due_to_raw_missing": 0,
                },
            ]
        )

        aggregated_df = aggregate_analysis_ready_summary(summary_df)

        self.assertEqual(len(aggregated_df), 1)
        self.assertEqual(aggregated_df.iloc[0]["model_name"], "last_value")

    def test_relative_degradation_and_imputation_dependence_are_computed(self) -> None:
        aggregated_df = pd.DataFrame(
            [
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "last_value",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.0,
                    "is_clean_reference": True,
                    "forecasting_mae": 1.0,
                    "forecasting_mse": 1.0,
                    "forecasting_rmse": 1.0,
                    "forecasting_mape": 10.0,
                    "forecasting_mape_is_valid": True,
                },
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "last_value",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.1,
                    "is_clean_reference": False,
                    "forecasting_mae": 1.5,
                    "forecasting_mse": 2.25,
                    "forecasting_rmse": 1.5,
                    "forecasting_mape": 15.0,
                    "forecasting_mape_is_valid": True,
                },
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "mean",
                    "model_name": "last_value",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.1,
                    "is_clean_reference": False,
                    "forecasting_mae": 2.0,
                    "forecasting_mse": 4.0,
                    "forecasting_rmse": 2.0,
                    "forecasting_mape": 20.0,
                    "forecasting_mape_is_valid": True,
                },
            ]
        )

        relative_df = build_relative_degradation_table(aggregated_df)
        dependence_df = build_imputation_dependence_table(aggregated_df)

        zero_row = relative_df[relative_df["imputer"] == "zero"].iloc[0]
        self.assertAlmostEqual(zero_row["relative_degradation_forecasting_rmse"], 0.5)
        self.assertEqual(int(dependence_df.iloc[0]["imputer_count"]), 2)
        self.assertAlmostEqual(dependence_df.iloc[0]["forecasting_rmse_range"], 0.5)

    def test_rank_stability_tables_are_generated(self) -> None:
        aggregated_df = pd.DataFrame(
            [
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "model_a",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.0,
                    "is_clean_reference": True,
                    "forecasting_mae": 1.0,
                    "forecasting_rmse": 1.0,
                },
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "model_b",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.0,
                    "is_clean_reference": True,
                    "forecasting_mae": 2.0,
                    "forecasting_rmse": 2.0,
                },
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "model_a",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.1,
                    "is_clean_reference": False,
                    "forecasting_mae": 2.5,
                    "forecasting_rmse": 2.5,
                },
                {
                    "dataset_path": "a.csv",
                    "mode": "long_univariate",
                    "series_id": "OT",
                    "protocol_type": "fixed_imputer_forecasting",
                    "imputer": "zero",
                    "model_name": "model_b",
                    "lookback": 96,
                    "horizon": 96,
                    "missing_mechanism": "point",
                    "missing_ratio": 0.1,
                    "is_clean_reference": False,
                    "forecasting_mae": 2.0,
                    "forecasting_rmse": 2.0,
                },
            ]
        )

        setting_df, model_df = build_rank_stability_tables(aggregated_df)

        self.assertFalse(setting_df.empty)
        self.assertFalse(model_df.empty)
        rmse_setting = setting_df[setting_df["ranking_metric"] == "forecasting_rmse"].iloc[0]
        self.assertTrue(rmse_setting["top1_changed"])


if __name__ == "__main__":
    unittest.main()
