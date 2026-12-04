"""Train and evaluate EXP-6 on naturally missing datasets.

Missing-aware models consume the raw natural series (NaN + mask).
Non-missing-aware models impute with SAITS, then forecast.
Test MSE/MAE score only originally observed entries; imputed fills are never y_true.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml"
RUN_LIST = REPO_ROOT / "outputs" / "benchmark_run_lists" / "exp6_runs.csv"
OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp6"
SCENARIO = "Real observed missing"
TASK_KEYS = [
    "model_id",
    "base_dataset",
    "missing_scenario",
    "missing_ratio",
    "lookback",
    "forecast_length",
    "seed",
]


def _run(command: list[str]) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _expected_run_count(config: dict) -> int:
    # 6 missing-aware + (optional) 11 selected non-missing × 3 datasets × 2 lookbacks.
    workflow = config.get("workflow", {})
    return 102 if workflow.get("natural_missing_imputation_ready") else 36


def _prepare_run_list(model_ids: list[str] | None) -> tuple[pd.DataFrame, list[str], int]:
    _run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark" / "generate_run_list.py"),
            "--rq-ids",
            "exp_6",
            "--output-csv",
            str(RUN_LIST),
        ]
    )
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    expected = _expected_run_count(config)
    runs = pd.read_csv(RUN_LIST)
    all_models = sorted(runs["model_id"].astype(str).unique())
    if len(runs) != expected:
        raise RuntimeError(f"Expected {expected} EXP-6 runs, got {len(runs)}")
    if set(runs["missing_scenario"]) != {SCENARIO}:
        raise RuntimeError("EXP-6 must contain only naturally observed missing runs")
    if set(runs["missing_ratio"].astype(str)) != {"natural"}:
        raise RuntimeError("EXP-6 missing_ratio must be 'natural'")
    if model_ids:
        wanted = [str(model_id).strip().lower() for model_id in model_ids]
        unknown = sorted(set(wanted) - set(all_models))
        if unknown:
            raise RuntimeError(f"Unknown EXP-6 model ids: {unknown}")
        runs = runs[runs["model_id"].astype(str).isin(wanted)].copy()
        models = sorted(wanted)
        runs.to_csv(RUN_LIST, index=False)
    else:
        models = all_models
    return runs, models, len(runs)


def _validate_result_rows(frame: pd.DataFrame, expected_rows: int) -> None:
    if len(frame) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} result rows, got {len(frame)}")
    if not frame["run_status"].eq("success").all():
        raise RuntimeError("Result rows contain failed runs")
    metrics = frame[["mse", "mae"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(metrics.to_numpy(dtype=float)).all():
        raise RuntimeError("Result rows contain non-finite metrics")
    if frame.duplicated(TASK_KEYS).any():
        raise RuntimeError("Result rows contain duplicate task keys")
    if "target_channel" in frame and frame["target_channel"].notna().any():
        nonempty = frame["target_channel"].astype(str).str.strip()
        if nonempty.ne("").any():
            raise RuntimeError("EXP-6 must use multivariate-to-multivariate evaluation")
    if "ground_truth_source" in frame and not frame["ground_truth_source"].eq("natural_observed").all():
        raise RuntimeError("EXP-6 must score against the original natural series")


def _load_results(models: list[str], expected_per_model: int) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for model_id in models:
        path = OUTPUT_DIR / f"{model_id}_results.csv"
        frame = pd.read_csv(path)
        _validate_result_rows(frame, expected_per_model)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _write_summary(results: pd.DataFrame, models: list[str]) -> None:
    summary_rows: list[dict[str, object]] = []
    for model_id in models:
        model_results = results[results["model_id"] == model_id]
        summary_rows.append(
            {
                "model_id": model_id,
                "total_runs": int(len(model_results)),
                "success_runs": int(model_results["run_status"].eq("success").sum()),
                "failed_runs": int(model_results["run_status"].eq("failed").sum()),
                "mean_mse": float(model_results["mse"].mean()),
                "mean_mae": float(model_results["mae"].mean()),
                "elapsed_sec": float(model_results["elapsed_sec"].sum()),
                "result_csv": str((OUTPUT_DIR / f"{model_id}_results.csv").relative_to(REPO_ROOT)),
            }
        )
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "pipeline_summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--model-ids",
        nargs="+",
        default=None,
        help="Optional subset of EXP-6 model ids (default: all models in the run list).",
    )
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs, models, expected = _prepare_run_list(args.model_ids)
    expected_per_model = expected // len(models)
    train_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "benchmark" / "train_forecasters.py"),
        "--experiment-ids",
        "exp_6",
        "--model-ids",
        *models,
    ]
    if args.device:
        train_command.extend(["--device", args.device])

    eval_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "benchmark" / "run_pipeline.py"),
        "--run-list",
        str(RUN_LIST),
        "--rq-ids",
        "exp_6",
        "--model-ids",
        *models,
        "--output-dir",
        str(OUTPUT_DIR),
    ]
    if args.dry_run:
        _run([*train_command, "--dry-run"])
        print(" ".join(eval_command))
        return 0
    if not args.skip_training:
        _run(train_command)
    if not args.skip_evaluation:
        _run(eval_command)
        results = _load_results(models, expected_per_model)
        _write_summary(results, models)
        print(f"EXP-6 complete: runs={len(results)} output={OUTPUT_DIR}")
    else:
        print(f"EXP-6 training finished: planned_runs={len(runs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
