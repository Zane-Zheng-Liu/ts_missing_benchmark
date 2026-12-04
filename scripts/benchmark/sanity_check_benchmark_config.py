"""Sanity checks for benchmark_missing_forecasting.yaml rules."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK_CONFIG = REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml"
DEFAULT_MODEL_GROUPS = REPO_ROOT / "config" / "model_groups.yaml"

NATURAL_DATASETS = {"PhysioNet2012", "Air Quality", "Human Activity"}
RQ2_IMPUTATION_METHODS = {"Linear", "KNN", "SAITS", "CSDI", "rGAIN", "BRITS", "GP-VAE"}
EXPECTED_EXPERIMENTS = {f"exp_{index}" for index in range(1, 7)}
SELECTED_NON_MISSING_MODELS = {
    "dlinear",
    "patchtst",
    "itransformer",
    "timesnet",
    "timemixer",
    "softs",
    "vpnet",
    "sempo",
    "condygnet",
    "cgtfra",
    "timees",
}


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def check_benchmark_config(config: dict[str, Any], model_groups: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    benchmark = config["benchmark"]
    split = config.get("split", {})

    if benchmark.get("forecast_length") != 96:
        errors.append("benchmark.forecast_length must be 96.")
    if benchmark.get("seed") != 2026:
        errors.append("benchmark.seed must be 2026.")
    if benchmark.get("multi_seed") is not False:
        errors.append("benchmark.multi_seed must be false.")
    if float(split.get("train_ratio", 0.7)) != 0.7:
        errors.append("split.train_ratio must be 0.7.")
    if float(split.get("val_ratio", 0.1)) != 0.1:
        errors.append("split.val_ratio must be 0.1.")
    if float(split.get("test_ratio", 0.2)) != 0.2:
        errors.append("split.test_ratio must be 0.2.")

    aware_group = model_groups["missing_aware_forecasting_models"]
    non_missing_group = model_groups["non_missing_forecasting_models"]
    if int(aware_group["count"]) != 6:
        errors.append("missing_aware_forecasting_models.count must be 6.")
    if int(non_missing_group["count"]) != 15:
        errors.append("non_missing_forecasting_models.count must be 15.")
    if not aware_group.get("handles_missing_input"):
        errors.append("missing_aware_forecasting_models must handle missing input.")
    if non_missing_group.get("handles_missing_input"):
        errors.append("non_missing_forecasting_models must not handle missing input directly.")
    if not non_missing_group.get("requires_precomputed_imputation"):
        errors.append("non_missing_forecasting_models must require precomputed imputation.")
    if len(aware_group.get("models", [])) != 6:
        errors.append("missing_aware_forecasting_models must list 6 models.")
    if len(non_missing_group.get("models", [])) != 15:
        errors.append("non_missing_forecasting_models must list 15 models.")

    selected_models = set(
        config.get("model_subsets", {}).get("selected_non_missing_models", [])
    )
    if selected_models != SELECTED_NON_MISSING_MODELS:
        errors.append(
            "selected_non_missing_models must match the specified 11-model subset."
        )

    workflow = config.get("workflow", {})
    best_imputation = workflow.get("best_imputation_method")
    if best_imputation is not None and best_imputation not in RQ2_IMPUTATION_METHODS:
        errors.append("workflow.best_imputation_method must be an EXP-1 method or null.")
    if best_imputation is not None and not workflow.get("exp_1_completed", False):
        errors.append("EXP-1 must be completed before selecting Best-IMP.")
    if workflow.get("natural_missing_imputation_ready") and best_imputation is None:
        errors.append("Natural-missing imputation variants require a selected Best-IMP.")

    experiments = config["research_questions"]
    if set(experiments) != EXPECTED_EXPERIMENTS:
        errors.append("research_questions must define exp_1 through exp_6.")

    for rq_id, rq_cfg in experiments.items():
        if rq_cfg.get("forecast_length") != 96:
            errors.append(f"{rq_id}: forecast_length must be 96.")
        if rq_cfg.get("seed") != 2026:
            errors.append(f"{rq_id}: seed must be 2026.")

        if rq_id == "exp_6":
            if set(rq_cfg["datasets"]) != NATURAL_DATASETS:
                errors.append("exp_6: datasets must match the natural-missing set.")
            if rq_cfg.get("missing_ratios") != "natural":
                errors.append("exp_6: missing_ratios must be 'natural'.")

        for model_run in rq_cfg.get("model_runs", []):
            group = model_run["model_group"]
            if group == "missing_aware_forecasting_models":
                if model_run.get("imputation") != "none":
                    errors.append(
                        f"{rq_id}: missing-aware models must use imputation=none."
                    )
            elif group == "non_missing_forecasting_models":
                if rq_id == "exp_1":
                    methods = set(model_run.get("imputation_methods", []))
                    if methods != RQ2_IMPUTATION_METHODS:
                        errors.append(
                            "exp_1: imputation_methods must match the RQ2 preprocessing set."
                        )
                if model_run.get("imputation") == "Best-IMP" and not model_run.get(
                    "requires_best_imputation"
                ):
                    errors.append(
                        f"{rq_id}: Best-IMP runs must declare requires_best_imputation."
                    )
            else:
                errors.append(f"{rq_id}: unknown model group {group!r}.")

        # EXP-3/4/6 depend on Best-IMP from EXP-1. EXP-5 is an independent Zero control.
        if rq_id in {"exp_3", "exp_4", "exp_6"}:
            if any(
                "exp_1_completed" not in model_run.get("requires_workflow_flags", [])
                for model_run in rq_cfg.get("model_runs", [])
            ):
                errors.append(f"{rq_id}: all model runs must wait for EXP-1 completion.")
            non_missing_runs = [
                model_run
                for model_run in rq_cfg.get("model_runs", [])
                if model_run["model_group"] == "non_missing_forecasting_models"
            ]
            if any(
                model_run.get("model_subset") != "selected_non_missing_models"
                for model_run in non_missing_runs
            ):
                errors.append(f"{rq_id}: must use the selected non-missing subset.")
        elif rq_id == "exp_5":
            non_missing_runs = [
                model_run
                for model_run in rq_cfg.get("model_runs", [])
                if model_run["model_group"] == "non_missing_forecasting_models"
            ]
            if not non_missing_runs:
                errors.append("exp_5: must include selected non-missing-aware models.")
            if any(
                model_run.get("model_subset") != "selected_non_missing_models"
                for model_run in non_missing_runs
            ):
                errors.append("exp_5: must use the selected non-missing subset.")
            if any(model_run.get("imputation") != "Zero" for model_run in non_missing_runs):
                errors.append("exp_5: imputation must be Zero.")

    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity-check benchmark config rules.")
    parser.add_argument("--config", type=Path, default=DEFAULT_BENCHMARK_CONFIG)
    parser.add_argument("--model-groups", type=Path, default=DEFAULT_MODEL_GROUPS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(args.config)
    model_groups = load_yaml(args.model_groups)
    errors = check_benchmark_config(config, model_groups)

    if errors:
        print("Benchmark config sanity check FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("Benchmark config sanity check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
