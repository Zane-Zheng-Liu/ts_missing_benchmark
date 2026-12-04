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


@unittest.skipIf(torch is None, "PyTorch is required for MOSES tests.")
class MOSESAdapterTests(unittest.TestCase):
    def test_registry_loads_moses(self) -> None:
        model = get_forecaster("moses")
        self.assertFalse(model.is_placeholder_model)
        self.assertTrue(model.supports_protocol(NATIVE_MISSING_AWARE_PROTOCOL))
        self.assertTrue(model.supports_protocol(FIXED_IMPUTER_PROTOCOL))
        self.assertTrue(model.supports_incomplete_input)
        self.assertTrue(model.supports_input_mask)

    def test_forward_complete_and_missing(self) -> None:
        model = get_forecaster("moses")
        x = np.random.randn(2, 48, 4).astype(np.float64)
        y = model.predict(x, horizon=24)
        self.assertEqual(y.shape, (2, 24, 4))

        x_missing = x.copy()
        x_missing[:, ::3, :] = np.nan
        y_missing = model.predict(x_missing, horizon=24)
        self.assertEqual(y_missing.shape, (2, 24, 4))
        self.assertFalse(np.isnan(y_missing).any())

    def test_forward_with_mask(self) -> None:
        model = get_forecaster("moses")
        x = np.random.randn(1, 48, 3).astype(np.float64)
        mask = np.random.rand(1, 48, 3) > 0.3
        y = model.predict(x, horizon=24, input_mask=mask)
        self.assertEqual(y.shape, (1, 24, 3))


if __name__ == "__main__":
    unittest.main()
