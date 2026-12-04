from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ts_missing_benchmark.pipeline.benchmark_pipeline import PipelineRunConfig, run_benchmark_pipeline

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "benchmark_missing_forecasting.yaml"
DEFAULT_RUN_LIST = PROJECT_ROOT / "outputs" / "benchmark_run_lists" / "missing_forecasting_runs.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "benchmark_results" / "server_runs"


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_rq_ids(dataset_set_name: str | None) -> tuple[str, ...]:
    if not dataset_set_name:
        return ()
    key = dataset_set_name.strip().lower()
    if key == "rq2":
        return ("exp_1", "exp_2")
    if key == "rq1":
        return ("exp_2", "exp_3", "exp_4", "exp_5")
    if key == "rq1_natural":
        return ("exp_2", "exp_6")
    raise ValueError(
        "Unsupported --data-set-name. Supported: rq1, rq1_natural, rq2"
    )


def _resolve_base_datasets(
    names: list[str] | None,
    dataset_aliases: dict[str, str],
) -> tuple[str, ...]:
    if not names:
        return ()
    resolved: list[str] = []
    for item in names:
        token = str(item).strip()
        if not token:
            continue
        resolved.append(dataset_aliases.get(token, token))
    return tuple(resolved)


def _parse_strategy_args(text: str) -> dict:
    payload = (text or "").strip()
    if not payload:
        return {}
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        if "," in payload and ":" in payload:
            manual: dict[str, object] = {}
            for chunk in payload.split(","):
                if ":" not in chunk:
                    continue
                key, value = chunk.split(":", 1)
                key = key.strip()
                value = value.strip()
                if not key:
                    continue
                if value.lower() in {"true", "false"}:
                    manual[key] = value.lower() == "true"
                else:
                    try:
                        manual[key] = int(value)
                    except ValueError:
                        try:
                            manual[key] = float(value)
                        except ValueError:
                            manual[key] = value
            if manual:
                parsed = manual
                return parsed
        try:
            parsed = yaml.safe_load(payload)
        except yaml.YAMLError:
            parsed = None
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("--strategy-args must parse to a mapping/dict.")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Server-friendly benchmark CLI (pipeline mode, model-major)."
    )
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-list", type=Path, default=DEFAULT_RUN_LIST)
    parser.add_argument("--model-name", nargs="+", default=["mixlinear"])
    parser.add_argument(
        "--data-name-list",
        nargs="*",
        default=[],
        help="Dataset display names or base_dataset names to include.",
    )
    parser.add_argument(
        "--data-set-name",
        default=None,
        help="Predefined dataset set selector: rq1 / rq1_natural / rq2",
    )
    parser.add_argument(
        "--strategy-args",
        default="{}",
        help="JSON string with strategy args, e.g. '{\"max_windows\":16,\"stride\":1}'.",
    )
    parser.add_argument(
        "--metrics",
        default="MSE,MAE",
        help="Expected metrics for validation (must match config).",
    )
    parser.add_argument(
        "--eval-backend",
        default="sequential",
        choices=["sequential"],
        help="Evaluation backend (currently only sequential).",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=0)
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--save-true-pred", action="store_true")
    parser.add_argument("--max-runs-per-model", type=int, default=None)
    parser.add_argument("--allow-eval-repair", action="store_true")
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Allow random initialization without checkpoints (debug only).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = _load_yaml(args.config_path)

    expected_metrics = [m.strip().upper() for m in args.metrics.split(",") if m.strip()]
    config_metrics = [str(x).upper() for x in config["benchmark"]["metrics"]]
    if expected_metrics != config_metrics:
        raise ValueError(
            f"--metrics mismatch. cli={expected_metrics}, config={config_metrics}"
        )

    strategy_args = _parse_strategy_args(args.strategy_args)
    max_windows = strategy_args.get("max_windows")
    stride = int(strategy_args.get("stride", 1))
    rq_ids = _resolve_rq_ids(args.data_set_name)
    base_datasets = _resolve_base_datasets(args.data_name_list, config.get("dataset_aliases", {}))

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.save_path or (DEFAULT_OUTPUT_ROOT / run_id)

    data_config = {
        "config_path": str(args.config_path),
        "run_list": str(args.run_list),
        "data_set_name": args.data_set_name,
        "data_name_list": args.data_name_list,
        "resolved_base_datasets": list(base_datasets),
    }
    model_config = {
        "model_name": args.model_name,
    }
    evaluation_config = {
        "metrics": expected_metrics,
        "eval_backend": args.eval_backend,
        "strategy_args": strategy_args,
        "max_runs_per_model": args.max_runs_per_model,
        "allow_eval_repair": bool(args.allow_eval_repair),
        "num_workers": args.num_workers,
        "timeout": args.timeout,
        "save_true_pred": bool(args.save_true_pred),
    }
    report_config = {
        "save_path": str(output_dir),
    }

    print("===== Benchmark CLI Plan =====")
    print(json.dumps(
        {
            "data_config": data_config,
            "model_config": model_config,
            "evaluation_config": evaluation_config,
            "report_config": report_config,
        },
        indent=2,
        ensure_ascii=False,
    ))

    if args.dry_run:
        print("Dry-run enabled, exiting without execution.")
        return 0

    pipeline_cfg = PipelineRunConfig(
        config_path=args.config_path,
        run_list_path=args.run_list,
        model_ids=tuple(str(x).strip().lower() for x in args.model_name),
        output_dir=output_dir,
        only_rq2=bool(args.data_set_name and args.data_set_name.strip().lower() == "rq2"),
        rq_ids=rq_ids,
        base_datasets=base_datasets,
        max_runs_per_model=args.max_runs_per_model,
        max_windows=max_windows,
        stride=stride,
        allow_eval_repair=bool(args.allow_eval_repair),
        require_checkpoints=not bool(args.allow_untrained),
    )

    started = perf_counter()
    result = run_benchmark_pipeline(pipeline_cfg)
    elapsed = perf_counter() - started

    cli_summary_path = output_dir / "cli_summary.json"
    cli_summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "data_config": data_config,
        "model_config": model_config,
        "evaluation_config": evaluation_config,
        "report_config": report_config,
        "pipeline_result": result,
        "elapsed_sec": elapsed,
    }
    with open(cli_summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("===== Benchmark CLI Finished =====")
    print(f"output_dir: {output_dir}")
    print(f"pipeline_summary_csv: {result['summary_csv']}")
    print(f"cli_summary_json: {cli_summary_path}")
    print(f"elapsed_sec: {elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
