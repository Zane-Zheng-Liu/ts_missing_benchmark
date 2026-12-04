from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
except ImportError:
    torch = None

from ts_missing_benchmark.forecasting.base import (
    FIXED_IMPUTER_PROTOCOL,
    NATIVE_MISSING_AWARE_PROTOCOL,
)
from ts_missing_benchmark.forecasting.registry import get_forecaster


@unittest.skipIf(torch is None, "PyTorch is required for ODE-RNN tests.")
class ODERNNAdapterTests(unittest.TestCase):
    def test_registry_loads_ode_rnn(self) -> None:
        model = get_forecaster("ode_rnn")
        self.assertFalse(model.is_placeholder_model)
        self.assertTrue(model.supports_protocol(NATIVE_MISSING_AWARE_PROTOCOL))
        self.assertTrue(model.supports_protocol(FIXED_IMPUTER_PROTOCOL))
        self.assertTrue(model.supports_incomplete_input)
        self.assertTrue(model.supports_input_mask)

    def test_forward_shape_complete_input(self) -> None:
        model = get_forecaster("ode_rnn")
        x = np.random.randn(2, 96, 7).astype(np.float64)
        y = model.predict(x, horizon=96)
        self.assertEqual(y.shape, (2, 96, 7))

    def test_forward_with_nan_input(self) -> None:
        model = get_forecaster("ode_rnn")
        x = np.random.randn(2, 96, 7).astype(np.float64)
        x[:, ::3, :] = np.nan
        y = model.predict(x, horizon=48)
        self.assertEqual(y.shape, (2, 48, 7))
        self.assertFalse(np.isnan(y).any())

    def test_forward_with_observed_mask(self) -> None:
        model = get_forecaster("ode_rnn")
        x = np.random.randn(1, 96, 5).astype(np.float64)
        mask = np.random.rand(1, 96, 5) > 0.3
        y = model.predict(x, horizon=96, input_mask=mask)
        self.assertEqual(y.shape, (1, 96, 5))

    def test_parameter_count_is_lightweight(self) -> None:
        model = get_forecaster("ode_rnn")
        model.predict(np.random.randn(1, 96, 7).astype(np.float64), horizon=96)
        n_params = sum(p.numel() for p in model._model.parameters())
        self.assertLess(n_params, 2_000_000)


if __name__ == "__main__":
    unittest.main()
