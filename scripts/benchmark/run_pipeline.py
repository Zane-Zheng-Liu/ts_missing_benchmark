"""Model-major benchmark pipeline entrypoint (data -> model -> evaluation)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ts_missing_benchmark.pipeline.benchmark_pipeline import PipelineRunConfig, run_benchmark_pipeline

DEFAULT_CONFIG = REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml"
DEFAULT_RUN_LIST = REPO_ROOT / "outputs" / "benchmark_run_lists" / "missing_forecasting_runs.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "pipeline_runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run model-major benchmark pipeline.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-list", type=Path, default=DEFAULT_RUN_LIST)
    parser.add_argument(
        "--model-ids",
        nargs="+",
        default=["mixlinear"],
        help="One or more model ids from registry/run-list.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--only-rq2", action="store_true")
    parser.add_argument("--rq-ids", nargs="*", default=[])
    parser.add_argument("--base-datasets", nargs="*", default=[])
    parser.add_argument("--max-runs-per-model", type=int, default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--allow-eval-repair", action="store_true")
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Allow random initialization without checkpoints (debug only).",
    )
    parser.add_argument(
        "--target-channel",
        type=int,
        default=None,
        help=(
            "Score only this channel (multivariate-to-single). "
            "Use -1 for the last numeric feature. Default: all channels (M→M)."
        ),
    )
    parser.add_argument(
        "--no-record-eval-history",
        action="store_true",
        help="Skip per-window / per-horizon evaluation history (debug only).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = PipelineRunConfig(
        config_path=args.config,
        run_list_path=args.run_list,
        model_ids=tuple(args.model_ids),
        output_dir=args.output_dir,
        only_rq2=bool(args.only_rq2),
        rq_ids=tuple(args.rq_ids),
        base_datasets=tuple(args.base_datasets),
        max_runs_per_model=args.max_runs_per_model,
        max_windows=args.max_windows,
        stride=args.stride,
        allow_eval_repair=bool(args.allow_eval_repair),
        require_checkpoints=not bool(args.allow_untrained),
        target_channel=args.target_channel,
        record_eval_history=not bool(args.no_record_eval_history),
    )
    result = run_benchmark_pipeline(cfg)
    print("===== Pipeline Finished =====")
    print(f"models: {cfg.model_ids}")
    print(f"output_dir: {result['output_dir']}")
    print(f"summary_csv: {result['summary_csv']}")
    if result.get("eval_window_history_csv"):
        print(f"eval_window_history_csv: {result['eval_window_history_csv']}")
    if result.get("eval_horizon_history_csv"):
        print(f"eval_horizon_history_csv: {result['eval_horizon_history_csv']}")
    print(f"total_elapsed_sec: {result['total_elapsed_sec']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
