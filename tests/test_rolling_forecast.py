from __future__ import annotations

import unittest

import numpy as np

from ts_missing_benchmark.evaluation.rolling_forecast import evaluate_rolling_forecast


class _RepeatLastModel:
    def predict(self, x: np.ndarray, horizon: int, input_mask: np.ndarray | None = None) -> np.ndarray:
        last = x[:, -1:, :]
        return np.repeat(last, repeats=horizon, axis=1)


class RollingForecastTests(unittest.TestCase):
    def test_evaluate_rolling_forecast_returns_metrics(self) -> None:
        values = np.arange(500, dtype=float).reshape(250, 2)
        model = _RepeatLastModel()
        result = evaluate_rolling_forecast(
            model=model,
            values=values,
            lookback=24,
            horizon=12,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stride=2,
            normalize=False,
            max_windows=10,
        )
        self.assertGreater(result.window_count, 0)
        self.assertGreaterEqual(result.mse, 0.0)
        self.assertGreaterEqual(result.mae, 0.0)

    def test_metrics_use_clean_ground_truth_not_input_series(self) -> None:
        rng = np.random.default_rng(2026)
        clean = rng.normal(size=(300, 2))
        # Corrupted input history; if metrics used input as y_true they would differ.
        imputed = clean + 5.0
        model = _RepeatLastModel()
        against_input = evaluate_rolling_forecast(
            model=model,
            values=imputed,
            lookback=24,
            horizon=12,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stride=5,
            normalize=False,
            max_windows=8,
        )
        against_clean = evaluate_rolling_forecast(
            model=model,
            values=imputed,
            ground_truth_values=clean,
            lookback=24,
            horizon=12,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stride=5,
            normalize=False,
            max_windows=8,
        )
        self.assertNotAlmostEqual(against_input.mse, against_clean.mse)
        self.assertGreater(against_clean.mse, against_input.mse)

    def test_record_history_returns_window_and_horizon_curves(self) -> None:
        values = np.arange(500, dtype=float).reshape(250, 2)
        model = _RepeatLastModel()
        result = evaluate_rolling_forecast(
            model=model,
            values=values,
            lookback=24,
            horizon=12,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stride=2,
            normalize=False,
            max_windows=10,
            record_history=True,
        )
        self.assertEqual(len(result.window_mse), result.window_count)
        self.assertEqual(len(result.window_mae), result.window_count)
        self.assertEqual(len(result.window_origins), result.window_count)
        self.assertEqual(len(result.horizon_mse), 12)
        self.assertEqual(len(result.horizon_mae), 12)

    def test_natural_missing_scores_only_observed_targets(self) -> None:
        rng = np.random.default_rng(2026)
        natural = rng.normal(size=(300, 2))
        natural[200:, 0] = np.nan
        imputed = np.nan_to_num(natural, nan=99.0)
        model = _RepeatLastModel()
        observed_only = evaluate_rolling_forecast(
            model=model,
            values=imputed,
            ground_truth_values=natural,
            lookback=24,
            horizon=12,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stride=5,
            normalize=False,
            max_windows=8,
        )
        filled_as_truth = evaluate_rolling_forecast(
            model=model,
            values=imputed,
            ground_truth_values=imputed,
            lookback=24,
            horizon=12,
            train_ratio=0.7,
            val_ratio=0.1,
            test_ratio=0.2,
            stride=5,
            normalize=False,
            max_windows=8,
        )
        self.assertTrue(np.isfinite(observed_only.mse))
        self.assertNotAlmostEqual(observed_only.mse, filled_as_truth.mse)

    def test_invalid_split_raises(self) -> None:
        values = np.arange(200, dtype=float).reshape(100, 2)
        model = _RepeatLastModel()
        with self.assertRaises(ValueError):
            evaluate_rolling_forecast(
                model=model,
                values=values,
                lookback=24,
                horizon=12,
                train_ratio=0.8,
                val_ratio=0.1,
                test_ratio=0.2,
            )


if __name__ == "__main__":
    unittest.main()
