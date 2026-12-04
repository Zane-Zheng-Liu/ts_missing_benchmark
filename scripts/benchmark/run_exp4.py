"""Run EXP-4 and reuse the matching EXP-3 block-missing ratio-0.3 runs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml"
RUN_LIST = REPO_ROOT / "outputs" / "benchmark_run_lists" / "exp4_runs.csv"
PENDING_RUN_LIST = (
    REPO_ROOT / "outputs" / "benchmark_run_lists" / "exp4_runs_to_evaluate.csv"
)
EXP3_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp3"
FRESH_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp4_new"
OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp4"
REUSE_RATIO = 0.3
PENDING_RATIOS = (0.1, 0.5, 0.7)
SCENARIO = "Subsequence/Block Missing"
# Formal EXP-4 grid: 17 models × 4 datasets × 2 lookbacks × 4 ratios = 544.
EXPECTED_MODELS = 17
EXPECTED_RUNS = 544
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


def _prepare_run_lists(model_ids: list[str] | None) -> tuple[pd.DataFrame, list[str]]:
    _run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark" / "generate_run_list.py"),
            "--rq-ids",
            "exp_4",
            "--output-csv",
            str(RUN_LIST),
        ]
    )
    runs = pd.read_csv(RUN_LIST)
    all_models = sorted(runs["model_id"].astype(str).unique())
    if len(runs) != EXPECTED_RUNS or len(all_models) != EXPECTED_MODELS:
        raise RuntimeError(
            f"Expected {EXPECTED_RUNS} EXP-4 runs across {EXPECTED_MODELS} models, "
            f"got {len(runs)}/{len(all_models)}"
        )
    if set(pd.to_numeric(runs["missing_ratio"]).unique()) != {0.1, 0.3, 0.5, 0.7}:
        raise RuntimeError("EXP-4 missing-ratio grid is incorrect")
    if set(runs["missing_scenario"]) != {SCENARIO}:
        raise RuntimeError("EXP-4 must contain only block-missing runs")

    if model_ids:
        wanted = [str(model_id).strip().lower() for model_id in model_ids]
        unknown = sorted(set(wanted) - set(all_models))
        if unknown:
            raise RuntimeError(f"Unknown EXP-4 model ids: {unknown}")
        runs = runs[runs["model_id"].astype(str).isin(wanted)].copy()
        models = sorted(wanted)
    else:
        models = all_models

    pending = runs[~np.isclose(pd.to_numeric(runs["missing_ratio"]), REUSE_RATIO)].copy()
    expected_pending = len(models) * 4 * 2 * len(PENDING_RATIOS)
    if len(pending) != expected_pending:
        raise RuntimeError(
            f"Expected {expected_pending} new EXP-4 runs, got {len(pending)}"
        )
    PENDING_RUN_LIST.parent.mkdir(parents=True, exist_ok=True)
    pending.to_csv(PENDING_RUN_LIST, index=False)
    return runs, models


def _validate_result_rows(frame: pd.DataFrame, expected_rows: int, ratios: set[float]) -> None:
    if len(frame) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} result rows, got {len(frame)}")
    if not frame["run_status"].eq("success").all():
        raise RuntimeError("Result rows contain failed runs")
    if not np.isfinite(frame[["mse", "mae"]]).all().all():
        raise RuntimeError("Result rows contain non-finite metrics")
    if frame.duplicated(TASK_KEYS).any():
        raise RuntimeError("Result rows contain duplicate task keys")
    if set(pd.to_numeric(frame["missing_ratio"]).unique()) != ratios:
        raise RuntimeError("Result rows contain an unexpected ratio grid")
    if set(frame["missing_scenario"]) != {SCENARIO}:
        raise RuntimeError("Result rows contain a non-block missing scenario")
    if "target_channel" in frame and frame["target_channel"].notna().any():
        raise RuntimeError("EXP-4 must use multivariate-to-multivariate evaluation")


def _resolve_exp3_model_csv(model_id: str) -> Path:
    candidates = [
        EXP3_DIR / f"{model_id}_results.csv",
        EXP3_DIR / f"{model_id}_eval.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Missing EXP-3 results for {model_id}. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def _load_full_results(models: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for model_id in models:
        fresh = pd.read_csv(FRESH_DIR / f"{model_id}_results.csv")
        _validate_result_rows(fresh, 24, set(PENDING_RATIOS))

        exp3 = pd.read_csv(_resolve_exp3_model_csv(model_id))
        reused = exp3[
            np.isclose(pd.to_numeric(exp3["missing_ratio"]), REUSE_RATIO)
            & (exp3["missing_scenario"] == SCENARIO)
        ].copy()
        expected_reuse = 8
        if len(reused) != expected_reuse:
            raise RuntimeError(
                f"{model_id}: expected {expected_reuse} reusable EXP-3 block@0.3 rows, "
                f"got {len(reused)}. Complete the missing EXP-3 eval first."
            )
        _validate_result_rows(reused, expected_reuse, {REUSE_RATIO})
        reused["research_question"] = "exp_4"

        combined = pd.concat([fresh, reused], ignore_index=True).sort_values(
            ["base_dataset", "missing_ratio", "lookback"]
        )
        _validate_result_rows(combined, 32, {0.1, 0.3, 0.5, 0.7})
        frames.append(combined)
    return pd.concat(frames, ignore_index=True)


def _read_exp3_history(path: Path, models: set[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=200_000):
        keep = chunk[
            chunk["model_id"].astype(str).isin(models)
            & np.isclose(pd.to_numeric(chunk["missing_ratio"]), REUSE_RATIO)
            & (chunk["missing_scenario"] == SCENARIO)
        ].copy()
        if not keep.empty:
            keep["research_question"] = "exp_4"
            frames.append(keep)
    if not frames:
        raise RuntimeError(f"No reusable EXP-3 history rows found in {path}")
    return pd.concat(frames, ignore_index=True)


def _load_exp3_history(name: str, models: list[str]) -> pd.DataFrame:
    combined = EXP3_DIR / name
    if combined.is_file():
        return _read_exp3_history(combined, set(models))

    # Per-model evaluate_model.py outputs: {model}_eval_window_history.csv
    suffix = name.replace("eval_", "eval_", 1)
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for model_id in models:
        path = EXP3_DIR / f"{model_id}_{suffix}"
        alt = EXP3_DIR / f"{model_id}_eval_{name.removeprefix('eval_')}"
        chosen = path if path.is_file() else alt if alt.is_file() else None
        if chosen is None:
            missing.append(model_id)
            continue
        frames.append(_read_exp3_history(chosen, {model_id}))
    if missing:
        raise FileNotFoundError(
            f"Missing EXP-3 {name} for models: {missing}. "
            f"Tried {combined} and per-model *_{suffix} files."
        )
    return pd.concat(frames, ignore_index=True)


def _merge_eval_history(name: str, results: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    fresh = pd.read_csv(FRESH_DIR / name)
    reused = _load_exp3_history(name, models)
    if list(fresh.columns) != list(reused.columns):
        raise RuntimeError(f"{name} column mismatch between EXP-4 and EXP-3")
    combined = pd.concat([fresh, reused], ignore_index=True)
    if combined.duplicated([column for column in combined.columns if column not in {"mse", "mae"}]).any():
        raise RuntimeError(f"{name} contains duplicate process rows")
    if not np.isfinite(combined[["mse", "mae"]]).all().all():
        raise RuntimeError(f"{name} contains non-finite metrics")

    grouped = combined.groupby(TASK_KEYS)[["mse", "mae"]].mean().reset_index()
    checked = results.merge(grouped, on=TASK_KEYS, suffixes=("_result", "_history"), validate="one_to_one")
    for metric in ("mse", "mae"):
        difference = (checked[f"{metric}_result"] - checked[f"{metric}_history"]).abs().max()
        if difference > 1e-12:
            raise RuntimeError(f"{name} does not reconstruct {metric}: max difference={difference}")
    return combined


def _write_outputs(results: pd.DataFrame, models: list[str]) -> None:
    window_history = _merge_eval_history("eval_window_history.csv", results, models)
    horizon_history = _merge_eval_history("eval_horizon_history.csv", results, models)
    expected_horizon = len(results) * 96
    if len(horizon_history) != expected_horizon:
        raise RuntimeError(
            f"Expected {expected_horizon} horizon rows, got {len(horizon_history)}"
        )
    if len(window_history) != int(results["rolling_window_count"].sum()):
        raise RuntimeError("Window-history row count does not match result metadata")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    for model_id in models:
        model_results = results[results["model_id"] == model_id].copy()
        result_path = OUTPUT_DIR / f"{model_id}_results.csv"
        model_results.to_csv(result_path, index=False)
        reused_count = int(
            np.isclose(pd.to_numeric(model_results["missing_ratio"]), REUSE_RATIO).sum()
        )
        summary_rows.append(
            {
                "model_id": model_id,
                "total_runs": int(len(model_results)),
                "success_runs": int((model_results["run_status"] == "success").sum()),
                "failed_runs": int((model_results["run_status"] != "success").sum()),
                "reused_exp3_runs": reused_count,
                "mean_mse": float(model_results["mse"].mean()),
                "mean_mae": float(model_results["mae"].mean()),
                "elapsed_sec": float(model_results["elapsed_sec"].sum()),
                "result_csv": str(result_path.relative_to(REPO_ROOT)),
            }
        )
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "pipeline_summary.csv", index=False)
    window_history.to_csv(OUTPUT_DIR / "eval_window_history.csv", index=False)
    horizon_history.to_csv(OUTPUT_DIR / "eval_horizon_history.csv", index=False)


def _collect_epoch_history(models: list[str]) -> None:
    temporary = FRESH_DIR / "_all_training_epoch_history.csv"
    _run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark" / "collect_epoch_history.py"),
            "--missing-type-only",
            "--output",
            str(temporary),
        ]
    )
    history = pd.read_csv(temporary)
    ratio = pd.to_numeric(history["missing_ratio"], errors="coerce")
    selected = history[
        history["model_id"].astype(str).isin(models)
        & (history["missing_type"].astype(str) == "subsequence_missing")
        & ratio.isin([0.1, 0.3, 0.5, 0.7])
    ].copy()
    selected.to_csv(OUTPUT_DIR / "training_epoch_history.csv", index=False)
    temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-ids",
        nargs="*",
        default=None,
        help="Optional subset of EXP-4 models (default: all 18).",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-epoch-collection", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    _, models = _prepare_run_lists(args.model_ids)
    train_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "benchmark" / "train_forecasters.py"),
        "--experiment-ids",
        "exp_4",
        "--model-ids",
        *models,
        "--missing-ratios",
        *(str(value) for value in PENDING_RATIOS),
    ]
    if args.device:
        train_command.extend(["--device", args.device])

    eval_command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "benchmark" / "run_pipeline.py"),
        "--run-list",
        str(PENDING_RUN_LIST),
        "--rq-ids",
        "exp_4",
        "--model-ids",
        *models,
        "--output-dir",
        str(FRESH_DIR),
    ]
    if args.dry_run:
        _run([*train_command, "--dry-run"])
        print(" ".join(eval_command))
        return 0
    if not args.skip_training:
        _run(train_command)
    if not args.skip_evaluation:
        _run(eval_command)

    results = _load_full_results(models)
    _write_outputs(results, models)
    if not args.skip_epoch_collection:
        _collect_epoch_history(models)
    reused = int(np.isclose(pd.to_numeric(results["missing_ratio"]), REUSE_RATIO).sum())
    fresh = len(results) - reused
    print(
        f"EXP-4 complete: runs={len(results)} reused={reused} "
        f"trained_and_evaluated={fresh} output={OUTPUT_DIR}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
