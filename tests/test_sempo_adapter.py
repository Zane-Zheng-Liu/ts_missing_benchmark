from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ts_missing_benchmark.forecasting.adapters.sempo import SEMPOAdapter
from ts_missing_benchmark.forecasting.base import (
    FIXED_IMPUTER_PROTOCOL,
    NATIVE_MISSING_AWARE_PROTOCOL,
)
from ts_missing_benchmark.forecasting.registry import get_forecaster


class SEMPOAdapterTests(unittest.TestCase):
    def test_registry_loads_sempo(self) -> None:
        model = get_forecaster("sempo")
        self.assertFalse(model.is_placeholder_model)
        self.assertTrue(model.supports_protocol(FIXED_IMPUTER_PROTOCOL))
        self.assertFalse(model.supports_protocol(NATIVE_MISSING_AWARE_PROTOCOL))
        self.assertFalse(model.supports_input_mask)
        self.assertFalse(model.supports_incomplete_input)

    def test_predict_requires_checkpoint_when_path_is_set(self) -> None:
        model = SEMPOAdapter(checkpoint_path="__missing__/checkpoint.pth")
        x = np.random.randn(1, 96, 7).astype(np.float64)
        with self.assertRaises(FileNotFoundError):
            model.predict(x, horizon=96)

    def test_checkpoint_path_is_optional_for_training(self) -> None:
        model = get_forecaster("sempo", checkpoint_path=None)
        self.assertIsNone(model.checkpoint_path)

    def test_rejects_nan_input(self) -> None:
        model = get_forecaster("sempo")
        x = np.random.randn(1, 96, 7).astype(np.float64)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.predict(x, horizon=96)


if __name__ == "__main__":
    unittest.main()
