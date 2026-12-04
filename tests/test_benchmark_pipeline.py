from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ts_missing_benchmark.pipeline.benchmark_pipeline import PipelineRunConfig, run_benchmark_pipeline


class BenchmarkPipelineTests(unittest.TestCase):
    def test_pipeline_mixlinear_writes_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir) / "pipeline_output"
            result = run_benchmark_pipeline(
                PipelineRunConfig(
                    config_path=PROJECT_ROOT / "config" / "benchmark_missing_forecasting.yaml",
                    run_list_path=PROJECT_ROOT
                    / "outputs"
                    / "benchmark_run_lists"
                    / "missing_forecasting_runs.csv",
                    model_ids=("mixlinear",),
                    output_dir=output_dir,
                    only_rq2=True,
                    rq_ids=("exp_2",),
                    max_runs_per_model=1,
                    max_windows=8,
                    allow_eval_repair=True,
                )
            )
            self.assertTrue((output_dir / "mixlinear_results.csv").is_file())
            self.assertTrue((output_dir / "pipeline_summary.csv").is_file())
            self.assertTrue((output_dir / "eval_window_history.csv").is_file())
            self.assertTrue((output_dir / "eval_horizon_history.csv").is_file())
            self.assertEqual(result["model_count"], 1)


if __name__ == "__main__":
    unittest.main()
