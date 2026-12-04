from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ts_missing_benchmark.experiment.runner import run_benchmark_v0_1  # noqa: E402


def _base_config(csv_path: Path) -> dict:
    return {
        "benchmark_run_schema": {
            "version": "benchmark_run_schema_v0.1",
            "benchmark_name": "TS-Missing-Bench",
        },
        "run": {
            "profile": "benchmark_subset",
            "formal_benchmark": True,
        },
        "seed_list": [2024],
        "split": {
            "train_ratio": 0.7,
            "val_ratio": 0.1,
            "test_ratio": 0.2,
        },
        "forecast": {
            "lookback": 2,
            "horizon": 1,
        },
        "missingness": {
            "protocol_version": "v0.1",
            "apply_to": "history_only",
            "include_clean_reference": True,
            "ratios": [0.10],
            "types": [{"type": "point"}],
        },
        "experiment_grid": {
            "protocols": ["fixed_imputer_forecasting"],
            "imputers": ["zero"],
            "models": ["last_value"],
        },
        "models": {
            "official_runnable": ["last_value"],
            "placeholders": ["placeholder_model"],
            "excluded_future": [],
        },
        "datasets": [
            {
                "name": "toy",
                "csv_path": str(csv_path),
                "time_col": "date",
                "value_col": "data",
                "series_id_col": "cols",
                "series_selection": {
                    "strategy": "explicit",
                    "series_list": ["s1"],
                },
            }
        ],
        "output": {
            "root_dir": "outputs/benchmark_runs",
        },
    }


class BenchmarkSchemaTests(unittest.TestCase):
    def test_formal_run_rejects_placeholder_models(self) -> None:
        csv_text = "\n".join(
            [
                "date,data,cols",
                "2024-01-01,1.0,s1",
                "2024-01-02,2.0,s1",
                "2024-01-03,3.0,s1",
                "2024-01-04,4.0,s1",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "toy.csv"
            cfg_path = Path(tmp_dir) / "cfg.yaml"
            csv_path.write_text(csv_text, encoding="utf-8")
            cfg = _base_config(csv_path)
            cfg["experiment_grid"]["models"] = ["placeholder_model"]
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "placeholder models"):
                run_benchmark_v0_1(str(cfg_path))

    def test_run_benchmark_v01_returns_metadata(self) -> None:
        csv_text = "\n".join(
            [
                "date,data,cols",
                "2024-01-01,1.0,s1",
                "2024-01-02,2.0,s1",
                "2024-01-03,3.0,s1",
                "2024-01-04,4.0,s1",
                "2024-01-05,5.0,s1",
                "2024-01-06,6.0,s1",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "toy.csv"
            cfg_path = Path(tmp_dir) / "cfg.yaml"
            csv_path.write_text(csv_text, encoding="utf-8")
            cfg = _base_config(csv_path)
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            results, metadata = run_benchmark_v0_1(str(cfg_path))

        self.assertTrue(results)
        self.assertEqual(metadata["schema_version"], "benchmark_run_schema_v0.1")
        self.assertIn("last_value", metadata["official_runnable_models"])


if __name__ == "__main__":
    unittest.main()
