from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "exp"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ts_missing_benchmark.experiment.runner import build_experiment_run_specs  # noqa: E402
from ts_missing_benchmark.forecasting.base import (  # noqa: E402
    BaseForecaster,
    FIXED_IMPUTER_PROTOCOL,
    NATIVE_MISSING_AWARE_PROTOCOL,
)
from ts_missing_benchmark.forecasting.registry import (  # noqa: E402
    get_forecaster,
    register_forecaster,
)
from ts_missing_benchmark.imputation.simple_imputers import get_imputer  # noqa: E402
from ts_missing_benchmark.missing.protocol import MissingnessConfig  # noqa: E402


class DummyNativeAwareForecaster(BaseForecaster):
    supported_protocol_types = (
        FIXED_IMPUTER_PROTOCOL,
        NATIVE_MISSING_AWARE_PROTOCOL,
    )
    supports_incomplete_input = True
    supports_input_mask = True

    def predict(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        last = np.nan_to_num(x[:, -1:, :], nan=0.0)
        return np.repeat(last, repeats=horizon, axis=1)


class DualProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_forecaster("dummy_native", DummyNativeAwareForecaster)

    def test_current_naive_model_only_supports_protocol_i(self) -> None:
        model = get_forecaster("last_value")
        self.assertTrue(model.supports_protocol(FIXED_IMPUTER_PROTOCOL))
        self.assertFalse(model.supports_protocol(NATIVE_MISSING_AWARE_PROTOCOL))

    def test_forward_fill_imputes_each_window_independently(self) -> None:
        imputer = get_imputer("forward_fill")
        windows = np.array(
            [
                [[1.0], [np.nan], [3.0]],
                [[10.0], [np.nan], [30.0]],
            ]
        )

        imputed = imputer.impute(windows)

        self.assertEqual(imputed[0, 1, 0], 1.0)
        self.assertEqual(imputed[1, 1, 0], 10.0)

    def test_run_spec_builder_adds_native_jobs_only_for_supported_models(self) -> None:
        missingness_grid = [
            MissingnessConfig(
                protocol_version="v0.1",
                missing_type="point",
                missing_ratio=0.10,
            )
        ]

        run_specs, skipped_messages = build_experiment_run_specs(
            seed_list=[1],
            target_series_list=["OT"],
            missingness_grid=missingness_grid,
            protocol_types=[
                FIXED_IMPUTER_PROTOCOL,
                NATIVE_MISSING_AWARE_PROTOCOL,
            ],
            imputers=["zero", "mean"],
            models=["last_value", "dummy_native"],
        )

        native_specs = [
            spec for spec in run_specs if spec.protocol_type == NATIVE_MISSING_AWARE_PROTOCOL
        ]
        fixed_specs = [
            spec for spec in run_specs if spec.protocol_type == FIXED_IMPUTER_PROTOCOL
        ]

        self.assertEqual(len(native_specs), 1)
        self.assertEqual(native_specs[0].model_name, "dummy_native")
        self.assertEqual(native_specs[0].imputer_name, "none")
        self.assertEqual(len(fixed_specs), 4)
        self.assertTrue(
            any("last_value" in message for message in skipped_messages),
        )


if __name__ == "__main__":
    unittest.main()
