from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = Path(__file__).resolve().parent
PKG_ROOT = EXP_ROOT  # package: exp/ts_missing_benchmark
TOOLS_ROOT = EXP_ROOT / "tools"
for path in (PKG_ROOT, TOOLS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ts_missing_benchmark.experiment.aggregator import (
    save_jsonl,
    save_seed_aggregated_summary_csv,
    save_summary_csv,
)
from ts_missing_benchmark.experiment.runner import (
    build_benchmark_plan_v0_1,
    load_config,
    run_benchmark_v0_1,
)

from analyze_experiment_results import run_analysis
from plot_experiment_results import run_plotting


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run benchmark pipeline using benchmark_run_schema_v0.1 config.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to benchmark config YAML.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier. Defaults to timestamp.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show benchmark plan and exit without running experiments.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip analysis stage after benchmark execution.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip plotting stage after benchmark execution.",
    )
    parser.add_argument(
        "--analysis-output-dir",
        default=None,
        help="Optional custom analysis output directory. Defaults to <run_dir>/analysis.",
    )
    parser.add_argument(
        "--figures-output-dir",
        default=None,
        help="Optional custom figures output directory. Defaults to <run_dir>/figures.",
    )
    return parser.parse_args()


def build_output_paths(config: dict, run_id: str) -> dict[str, Path]:
    output_cfg = config["output"]
    root_dir = Path(output_cfg["root_dir"])
    schema_version = str(config["benchmark_run_schema"]["version"]).strip()
    run_profile = str(config["run"]["profile"]).strip()
    run_dir = root_dir / schema_version / run_profile / run_id
    result_dir = run_dir / "results"
    meta_dir = run_dir / "meta"
    return {
        "run_dir": run_dir,
        "result_dir": result_dir,
        "meta_dir": meta_dir,
        "summary_csv": result_dir / output_cfg.get("summary_csv", "summary.csv"),
        "detail_jsonl": result_dir / output_cfg.get("detail_jsonl", "detail_results.jsonl"),
        "seed_aggregated_csv": result_dir
        / output_cfg.get("seed_aggregated_summary_csv", "summary_aggregated_over_seeds.csv"),
        "metadata_json": meta_dir / "run_metadata.json",
        "config_snapshot_yaml": meta_dir / "config_snapshot.yaml",
        "analysis_dir": run_dir / "analysis",
        "figures_dir": run_dir / "figures",
    }


def _print_preflight(plan: dict, output_paths: dict[str, Path]) -> None:
    print("===== Benchmark Preflight =====")
    print(f"Schema version: {plan['schema_version']}")
    print(f"Run profile: {plan['run_profile']}")
    print(f"Formal benchmark: {plan['formal_benchmark']}")
    print(f"Estimated run dir: {output_paths['run_dir']}")
    print(f"Total planned runs: {plan['total_runs']}")
    print(f"Datasets selected: {plan['dataset_count']}")
    print(f"Seeds: {plan['seed_list']}")
    print(f"Models: {plan['selected_models']}")
    print(f"Imputers: {plan['selected_imputers']}")
    print(f"Protocols: {plan['selected_protocols']}")
    print(f"Missing types: {plan['selected_missing_types']}")
    print(f"Missing ratios: {plan['selected_missing_ratios']}")
    for dataset_plan in plan["dataset_plans"]:
        print(
            f"- dataset={dataset_plan.dataset_name}, series_count={len(dataset_plan.series_list)}, "
            f"series={dataset_plan.series_list}, planned_tasks={len(dataset_plan.run_specs)}"
        )
    if plan["skipped_messages"]:
        print("Skipped combinations:")
        for msg in plan["skipped_messages"]:
            print(f"  - {msg}")
    print("===== End Preflight =====")


def _log_slow_stage(stage_name: str, elapsed_sec: float, threshold_sec: float) -> None:
    if elapsed_sec >= threshold_sec:
        print(
            f"[slow-stage] stage={stage_name}, elapsed_sec={elapsed_sec:.2f}, "
            f"threshold_sec={threshold_sec:.2f}"
        )


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)
    preflight_started = perf_counter()
    plan = build_benchmark_plan_v0_1(str(config_path), _config=config)
    preflight_elapsed = perf_counter() - preflight_started

    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_paths = build_output_paths(config, run_id)
    _print_preflight(plan, output_paths)
    print(f"[timing] preflight_sec={preflight_elapsed:.2f}")

    if args.dry_run:
        print("Dry-run enabled, exiting without execution.")
        return

    output_paths["run_dir"].mkdir(parents=True, exist_ok=True)
    output_paths["result_dir"].mkdir(parents=True, exist_ok=True)
    output_paths["meta_dir"].mkdir(parents=True, exist_ok=True)

    experiment_started = perf_counter()
    results, metadata = run_benchmark_v0_1(str(config_path))
    experiment_elapsed = perf_counter() - experiment_started

    aggregation_started = perf_counter()
    save_summary_csv(results, output_paths["summary_csv"])
    save_jsonl(results, output_paths["detail_jsonl"])
    summary_df = pd.read_csv(output_paths["summary_csv"])
    save_seed_aggregated_summary_csv(summary_df, output_paths["seed_aggregated_csv"])
    aggregation_elapsed = perf_counter() - aggregation_started

    analysis_elapsed = 0.0
    plotting_elapsed = 0.0
    if not args.skip_analysis:
        analysis_started = perf_counter()
        analysis_output_dir = (
            Path(args.analysis_output_dir)
            if args.analysis_output_dir is not None
            else output_paths["analysis_dir"]
        )
        run_analysis(output_paths["summary_csv"], output_dir=analysis_output_dir)
        analysis_elapsed = perf_counter() - analysis_started
    else:
        print("Analysis stage skipped by --skip-analysis.")

    if not args.skip_plots:
        plotting_started = perf_counter()
        figures_output_dir = (
            Path(args.figures_output_dir)
            if args.figures_output_dir is not None
            else output_paths["figures_dir"]
        )
        run_plotting(output_paths["summary_csv"], output_dir=figures_output_dir)
        plotting_elapsed = perf_counter() - plotting_started
    else:
        print("Plotting stage skipped by --skip-plots.")

    runner_stage_timing = metadata.get("stage_timing_sec", {})
    merged_stage_timing = {
        "preflight": preflight_elapsed,
        "experiment_loop": experiment_elapsed,
        "aggregation": aggregation_elapsed,
        "analysis": analysis_elapsed,
        "plotting": plotting_elapsed,
        **runner_stage_timing,
    }

    _log_slow_stage("experiment_loop", experiment_elapsed, threshold_sec=60.0)
    _log_slow_stage("analysis", analysis_elapsed, threshold_sec=30.0)
    _log_slow_stage("plotting", plotting_elapsed, threshold_sec=30.0)

    metadata_payload = {
        "run_id": run_id,
        "config_path": str(config_path),
        "utc_created_at": datetime.now(UTC).isoformat(),
        "result_row_count": len(results),
        **metadata,
        "stage_timing_sec": merged_stage_timing,
    }
    with open(output_paths["metadata_json"], "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2, ensure_ascii=False)
    with open(output_paths["config_snapshot_yaml"], "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=False)

    print("===== Benchmark Run Finished =====")
    print(f"Run ID: {run_id}")
    print(f"Run dir: {output_paths['run_dir']}")
    print(f"Summary CSV: {output_paths['summary_csv']}")
    print(f"Detail JSONL: {output_paths['detail_jsonl']}")
    print(f"Seed aggregated CSV: {output_paths['seed_aggregated_csv']}")
    if not args.skip_analysis:
        print(
            "Analysis dir: "
            f"{Path(args.analysis_output_dir) if args.analysis_output_dir else output_paths['analysis_dir']}"
        )
    if not args.skip_plots:
        print(
            "Figures dir: "
            f"{Path(args.figures_output_dir) if args.figures_output_dir else output_paths['figures_dir']}"
        )
    print(f"Metadata JSON: {output_paths['metadata_json']}")
    print(f"Config snapshot: {output_paths['config_snapshot_yaml']}")
    print(
        "[timing] "
        f"experiment_sec={experiment_elapsed:.2f}, "
        f"aggregation_sec={aggregation_elapsed:.2f}, "
        f"analysis_sec={analysis_elapsed:.2f}, "
        f"plotting_sec={plotting_elapsed:.2f}"
    )


if __name__ == "__main__":
    main()
