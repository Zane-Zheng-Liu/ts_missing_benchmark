from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ts_missing_benchmark.forecasting.base import NATIVE_MISSING_AWARE_PROTOCOL
from ts_missing_benchmark.forecasting.adapters.s4m import (
    _build_distance_features,
    _stabilize_constant_features,
)
from ts_missing_benchmark.forecasting.registry import get_forecaster


class S4MAdapterTests(unittest.TestCase):
    def test_registry_loads_s4m(self) -> None:
        model = get_forecaster("s4m")
        self.assertTrue(model.supports_protocol(NATIVE_MISSING_AWARE_PROTOCOL))
        self.assertTrue(model.supports_input_mask)
        self.assertTrue(model.supports_incomplete_input)

    def test_stabilize_distance_values_for_row_missing_window(self) -> None:
        lookback, channels = 96, 7
        observed_mask = np.ones((1, lookback, channels), dtype=bool)
        # Simulate row-missing blocks: no observations in the whole lookback.
        observed_mask[:, 10:40, :] = False
        values = np.random.randn(1, lookback, channels).astype(np.float32)
        values[:, 10:40, :] = np.nan
        values = np.nan_to_num(values, nan=0.0)
        max_idx, min_idx, max_value, min_value = _build_distance_features(observed_mask, values)
        for feat in (
            _stabilize_constant_features(max_idx),
            _stabilize_constant_features(min_idx),
            _stabilize_constant_features(max_value),
            _stabilize_constant_features(min_value),
        ):
            std = feat.std(axis=1, keepdims=True)
            self.assertTrue(np.all(std > 0.0))

    def test_predict_requires_checkpoint(self) -> None:
        model = get_forecaster("s4m")
        x = np.random.randn(1, 96, 7).astype(np.float64)
        mask = np.ones_like(x, dtype=bool)
        with self.assertRaises(FileNotFoundError):
            model.predict(x, horizon=96, input_mask=mask)


if __name__ == "__main__":
    unittest.main()
