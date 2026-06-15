from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "exp"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ts_missing_benchmark.missing.mask_generator import (  # noqa: E402
    apply_benchmark_missingness,
)
from ts_missing_benchmark.missing.protocol import (  # noqa: E402
    MissingnessConfig,
    resolve_missingness_grid,
)


class MissingnessProtocolTests(unittest.TestCase):
    def test_point_missingness_is_reproducible(self) -> None:
        history = np.arange(24, dtype=float).reshape(2, 4, 3)
        original_missing = np.zeros_like(history, dtype=bool)
        config = MissingnessConfig(
            protocol_version="v0.1",
            missing_type="point",
            missing_ratio=0.20,
        )

        artifacts_a = apply_benchmark_missingness(
            history_windows=history,
            original_missing_mask=original_missing,
            config=config,
            base_seed=2024,
            audit_key="dataset=x|series=y|lookback=4|horizon=2|ratio=0.2",
        )
        artifacts_b = apply_benchmark_missingness(
            history_windows=history,
            original_missing_mask=original_missing,
            config=config,
            base_seed=2024,
            audit_key="dataset=x|series=y|lookback=4|horizon=2|ratio=0.2",
        )

        self.assertTrue(
            np.array_equal(
                artifacts_a.injected_missing_mask,
                artifacts_b.injected_missing_mask,
            )
        )
        self.assertEqual(
            artifacts_a.audit["audit_signature"],
            artifacts_b.audit["audit_signature"],
        )

    def test_original_and_injected_missingness_stay_distinguishable(self) -> None:
        history = np.arange(12, dtype=float).reshape(1, 4, 3)
        original_missing = np.zeros_like(history, dtype=bool)
        original_missing[0, 0, 0] = True
        history[0, 0, 0] = np.nan
        config = MissingnessConfig(
            protocol_version="v0.1",
            missing_type="point",
            missing_ratio=0.30,
        )

        artifacts = apply_benchmark_missingness(
            history_windows=history,
            original_missing_mask=original_missing,
            config=config,
            base_seed=7,
            audit_key="distinguishability",
        )

        self.assertTrue(artifacts.original_missing_mask[0, 0, 0])
        self.assertFalse(artifacts.injected_missing_mask[0, 0, 0])
        self.assertTrue(artifacts.combined_missing_mask[0, 0, 0])

    def test_block_missingness_targets_history_window_shape(self) -> None:
        history = np.arange(40, dtype=float).reshape(2, 5, 4)
        original_missing = np.zeros_like(history, dtype=bool)
        config = MissingnessConfig(
            protocol_version="v0.1",
            missing_type="block",
            missing_ratio=0.20,
            block_min=2,
            block_max=3,
        )

        artifacts = apply_benchmark_missingness(
            history_windows=history,
            original_missing_mask=original_missing,
            config=config,
            base_seed=11,
            audit_key="block-history-only",
        )

        self.assertEqual(artifacts.injected_missing_mask.shape, history.shape)
        self.assertEqual(artifacts.audit["history_shape"], [2, 5, 4])
        self.assertGreaterEqual(artifacts.audit["injected_missing_count"], 1)

    def test_missingness_grid_supports_required_ratios(self) -> None:
        config = {
            "missingness": {
                "protocol_version": "v0.1",
                "apply_to": "history_only",
                "ratios": [0.05, 0.10, 0.20, 0.30],
                "types": [
                    {"type": "point"},
                    {"type": "block", "block_min": 4, "block_max": 24},
                ],
            }
        }

        grid = resolve_missingness_grid(config)
        ratios = sorted({item.missing_ratio for item in grid})
        types = sorted({item.missing_type for item in grid})

        self.assertTrue({0.05, 0.10, 0.20, 0.30}.issubset(set(ratios)))
        self.assertIn(0.0, ratios)
        self.assertEqual(types, ["block", "point"])


if __name__ == "__main__":
    unittest.main()
