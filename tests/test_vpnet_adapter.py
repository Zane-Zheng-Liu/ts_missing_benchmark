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


@unittest.skipIf(torch is None, "PyTorch is required for VPNet tests.")
class VPNetAdapterTests(unittest.TestCase):
    def test_registry_loads_vpnet(self) -> None:
        model = get_forecaster("vpnet")
        self.assertFalse(model.is_placeholder_model)
        self.assertTrue(model.supports_protocol(FIXED_IMPUTER_PROTOCOL))
        self.assertFalse(model.supports_protocol(NATIVE_MISSING_AWARE_PROTOCOL))

    def test_forward_shape(self) -> None:
        model = get_forecaster("vpnet")
        x = np.random.randn(2, 96, 7).astype(np.float64)
        y = model.predict(x, horizon=96)
        self.assertEqual(y.shape, (2, 96, 7))

    def test_forward_shape_high_dim(self) -> None:
        model = get_forecaster("vpnet")
        x = np.random.randn(1, 96, 21).astype(np.float64)
        y = model.predict(x, horizon=192)
        self.assertEqual(y.shape, (1, 192, 21))

    def test_rejects_nan_input(self) -> None:
        model = get_forecaster("vpnet")
        x = np.random.randn(1, 96, 3).astype(np.float64)
        x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            model.predict(x, horizon=96)


if __name__ == "__main__":
    unittest.main()
