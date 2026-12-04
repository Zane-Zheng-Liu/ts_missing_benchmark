"""Expand benchmark config into a run list (CSV/JSONL) without loading data or training."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterator

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_CONFIG = REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml"
DEFAULT_MODEL_GROUPS = REPO_ROOT / "config" / "model_groups.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_model_ids(
    model_groups: dict[str, Any],
    group_name: str,
    selected_ids: list[str] | None = None,
) -> list[str]:
    group = model_groups[group_name]
    models = group.get("models", [])
    if not models:
        count = int(group["count"])
        model_ids = [f"{group_name}_{index + 1}" for index in range(count)]
    else:
        model_ids = [str(item["id"]) for item in models]
    if selected_ids is None:
        return model_ids
    selected = {str(model_id) for model_id in selected_ids}
    return [model_id for model_id in model_ids if model_id in selected]


def resolve_base_dataset(display_name: str, aliases: dict[str, str]) -> str:
    if display_name in aliases:
        return aliases[display_name]
    return display_name


def expand_rq(
    rq_id: str,
    rq_cfg: dict[str, Any],
    *,
    aliases: dict[str, str],
    scenario_registry: dict[str, dict[str, str]],
    imputation_method_map: dict[str, dict[str, str]],
    model_groups: dict[str, Any],
    model_subsets: dict[str, list[str]],
    workflow: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    if not rq_cfg.get("enabled", True):
        return

    lookbacks = rq_cfg["lookbacks"]
    forecast_length = rq_cfg["forecast_length"]
    seed = rq_cfg["seed"]

    datasets = rq_cfg["datasets"]
    scenarios = rq_cfg["missing_scenarios"]

    if rq_cfg["missing_ratios"] == "natural":
        ratios: list[Any] = ["natural"]
    else:
        ratios = rq_cfg["missing_ratios"]

    model_runs = rq_cfg.get("model_runs")
    if model_runs is None:
        model_runs = [{"model_group": rq_cfg["model_group"]}]

    for model_run in model_runs:
        if not model_run.get("enabled", True):
            continue
        required_flags = model_run.get("requires_workflow_flags", [])
        if any(not workflow.get(flag, False) for flag in required_flags):
            continue
        best_imputation = workflow.get("best_imputation_method")
        if model_run.get("requires_best_imputation") and not best_imputation:
            continue

        group_name = model_run["model_group"]
        selected_ids = model_run.get("model_ids")
        subset_name = model_run.get("model_subset")
        if subset_name is not None:
            selected_ids = model_subsets[subset_name]
        model_ids = resolve_model_ids(
            model_groups,
            group_name,
            selected_ids,
        )
        imputation_methods = model_run.get("imputation_methods")
        if imputation_methods is None:
            imputation_methods = [
                model_run.get("imputation", rq_cfg.get("imputation", "none"))
            ]
        imputation_methods = [
            best_imputation if method == "Best-IMP" else method
            for method in imputation_methods
        ]
        input_handling = model_run.get(
            "input_missing_handling",
            rq_cfg.get("input_missing_handling", ""),
        )

        for dataset in datasets:
            base_dataset = resolve_base_dataset(dataset, aliases)
            for scenario in scenarios:
                scenario_meta = scenario_registry[scenario]
                for ratio in ratios:
                    for lookback in lookbacks:
                        for imputation in imputation_methods:
                            if str(imputation).lower() == "none":
                                registry_imputation = scenario_meta.get(
                                    "imputation_method", "none"
                                )
                            else:
                                registry_imputation = imputation_method_map.get(
                                    imputation, {}
                                ).get("registry_imputation_method", imputation)
                            for model_id in model_ids:
                                yield {
                                    "research_question": rq_id,
                                    "dataset_display_name": dataset,
                                    "base_dataset": base_dataset,
                                    "missing_scenario": scenario,
                                    "registry_missing_type": scenario_meta.get(
                                        "missing_type", ""
                                    ),
                                    "registry_source_type": model_run.get(
                                        "registry_source_type",
                                        scenario_meta.get("source_type", ""),
                                    ),
                                    "missing_ratio": ratio,
                                    "lookback": lookback,
                                    "forecast_length": forecast_length,
                                    "seed": seed,
                                    "model_group": group_name,
                                    "model_id": model_id,
                                    "imputation_method": imputation,
                                    "registry_imputation_method": registry_imputation,
                                    "input_missing_handling": input_handling,
                                }


def expand_benchmark_config(config: dict[str, Any], model_groups: dict[str, Any]) -> list[dict[str, Any]]:
    benchmark = config["benchmark"]
    aliases = config["dataset_aliases"]
    scenario_registry = config["missing_scenario_registry"]
    imputation_method_map = config["imputation_methods"]
    model_subsets = config.get("model_subsets", {})
    workflow = config.get("workflow", {})

    runs: list[dict[str, Any]] = []
    for rq_id, rq_cfg in config["research_questions"].items():
        runs.extend(
            expand_rq(
                rq_id,
                rq_cfg,
                aliases=aliases,
                scenario_registry=scenario_registry,
                imputation_method_map=imputation_method_map,
                model_groups=model_groups,
                model_subsets=model_subsets,
                workflow=workflow,
            )
        )

    for run in runs:
        run["task"] = benchmark["task"]
        run["normalization"] = benchmark["normalization"]
        run["metrics"] = ",".join(benchmark["metrics"])

    return runs


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for run in runs:
        rq = run["research_question"]
        summary[rq] = summary.get(rq, 0) + 1
    summary["total"] = len(runs)
    return summary


def write_csv(runs: list[dict[str, Any]], output_path: Path) -> None:
    if not runs:
        raise ValueError("No runs to write.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(runs[0].keys())
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(runs)


def write_jsonl(runs: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for run in runs:
            handle.write(json.dumps(run, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate benchmark run list from YAML config.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_BENCHMARK_CONFIG,
        help="Benchmark config YAML path.",
    )
    parser.add_argument(
        "--model-groups",
        type=Path,
        default=DEFAULT_MODEL_GROUPS,
        help="Model groups YAML path.",
    )
    parser.add_argument(
        "--rq-ids",
        nargs="*",
        default=[],
        help="Optional research-question filter (e.g. exp_1). Empty = all RQs.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=REPO_ROOT / "outputs" / "benchmark_run_lists" / "missing_forecasting_runs.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL output path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(args.config)
    model_groups = load_yaml(args.model_groups)

    runs = expand_benchmark_config(config, model_groups)
    if args.rq_ids:
        wanted = {str(x).strip() for x in args.rq_ids if str(x).strip()}
        runs = [run for run in runs if str(run.get("research_question", "")).strip() in wanted]
        if not runs:
            raise ValueError(f"No runs left after --rq-ids filter {sorted(wanted)}")
    summary = summarize_runs(runs)

    write_csv(runs, args.output_csv)
    if args.output_jsonl is not None:
        write_jsonl(runs, args.output_jsonl)

    print("===== Run List Summary =====")
    for rq_id in sorted(key for key in summary if key != "total"):
        print(f"{rq_id}: {summary[rq_id]} runs")
    print(f"total: {summary['total']} runs")
    print(f"csv: {args.output_csv}")
    if args.output_jsonl is not None:
        print(f"jsonl: {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
