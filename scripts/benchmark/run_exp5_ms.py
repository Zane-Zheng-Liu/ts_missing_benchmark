"""Run full EXP-5 with multivariate input and one target channel.

The target is the last numeric feature in each CSV. Training loss, validation
metrics, and test metrics use only that target. Inputs retain every feature.
Artifacts are isolated from the main multivariate-to-multivariate benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark.train_forecasters import _resolve_training_config
from ts_missing_benchmark.data.data_source import LocalDataSource, VariantQuery
from ts_missing_benchmark.evaluation.rolling_forecast import evaluate_rolling_forecast
from ts_missing_benchmark.forecasting.registry import get_forecaster
from ts_missing_benchmark.training import IN_REPO_TRAINABLE_MODELS
from ts_missing_benchmark.training.forecasting import checkpoint_path, train_forecaster

CONFIG_PATH = REPO_ROOT / "config" / "model_training.yaml"
OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp5_ms"
RESULTS_PATH = OUTPUT_DIR / "test_metrics.csv"
SUMMARY_PATH = OUTPUT_DIR / "test_metrics_summary.csv"
FAILURES_PATH = OUTPUT_DIR / "failures.csv"
HISTORY_PATH = OUTPUT_DIR / "training_epoch_history.csv"
CHECKPOINT_ROOT = REPO_ROOT / "checkpoints" / "forecasting_ms"
MANIFEST_PATH = REPO_ROOT / "checkpoints" / "forecasting_ms_manifest.csv"

DEFAULT_MODELS = [
    "dlinear",
    "patchtst",
    "itransformer",
    "timesnet",
    "timemixer",
    "softs",
    "vpnet",
    "sempo",
]
DEFAULT_DATASETS = ["ETTm1", "electricity", "weather", "exchange_rate"]
DEFAULT_LOOKBACKS = [96, 336]
DEFAULT_RATIOS = [0.1, 0.3, 0.5, 0.7]
HORIZON = 96
MISSING_TYPE = "subsequence_missing"
IMPUTATION_METHOD = "Zero"
RESULT_COLUMNS = [
    "model_id",
    "dataset",
    "lookback",
    "missing_ratio",
    "target_channel",
    "target_feature",
    "mse",
    "mae",
    "rolling_window_count",
    "checkpoint_path",
]
FAILURE_COLUMNS = [
    "model_id",
    "dataset",
    "lookback",
    "missing_ratio",
    "stage",
    "error_type",
    "error_message",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-ids", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--lookbacks", nargs="+", type=int, default=DEFAULT_LOOKBACKS)
    parser.add_argument("--ratios", nargs="+", type=float, default=DEFAULT_RATIOS)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _release_cuda(device: str) -> None:
    gc.collect()
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.empty_cache()


def _write_outputs(
    results: list[dict[str, object]],
    failures: list[dict[str, object]],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(results, columns=RESULT_COLUMNS)
    result_df.to_csv(RESULTS_PATH, index=False)
    pd.DataFrame(failures, columns=FAILURE_COLUMNS).to_csv(FAILURES_PATH, index=False)
    if result_df.empty:
        pd.DataFrame().to_csv(SUMMARY_PATH, index=False)
        return

    by_model_ratio = (
        result_df.groupby(["model_id", "missing_ratio"], as_index=False)
        .agg(
            mean_mse=("mse", "mean"),
            mean_mae=("mae", "mean"),
            groups=("mse", "size"),
        )
        .assign(summary_level="model_ratio")
    )
    by_model = (
        result_df.groupby("model_id", as_index=False)
        .agg(
            mean_mse=("mse", "mean"),
            mean_mae=("mae", "mean"),
            groups=("mse", "size"),
        )
        .assign(missing_ratio="", summary_level="model_overall")
    )
    overall = pd.DataFrame(
        [
            {
                "model_id": "ALL_MODELS",
                "missing_ratio": "",
                "mean_mse": float(result_df["mse"].mean()),
                "mean_mae": float(result_df["mae"].mean()),
                "groups": len(result_df),
                "summary_level": "overall",
            }
        ]
    )
    pd.concat([by_model_ratio, by_model, overall], ignore_index=True).to_csv(
        SUMMARY_PATH, index=False
    )


def _collect_histories() -> None:
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "benchmark" / "collect_epoch_history.py"),
            "--checkpoint-root",
            str(CHECKPOINT_ROOT),
            "--output",
            str(HISTORY_PATH),
            "--missing-type-only",
        ],
        cwd=REPO_ROOT,
        check=True,
    )


def main() -> int:
    args = parse_args()
    model_ids = [str(value).strip().lower() for value in args.model_ids]
    unsupported = sorted(set(model_ids) - set(IN_REPO_TRAINABLE_MODELS))
    if unsupported:
        raise ValueError(f"Models not supported by in-repo training: {unsupported}")

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    protocol = config["training_protocol"]
    seed = int(protocol["seed"])
    tasks = [
        (model_id, dataset, lookback, float(ratio))
        for model_id in model_ids
        for ratio in args.ratios
        for dataset in args.datasets
        for lookback in args.lookbacks
    ]
    print(
        "protocol=multivariate-to-single experiment=exp_5 "
        "target_policy=last_numeric_column "
        f"tasks={len(tasks)} models={len(model_ids)} device={args.device} "
        f"overwrite={args.overwrite}",
        flush=True,
    )
    if args.dry_run:
        for index, task in enumerate(tasks, start=1):
            print(
                f"[{index}/{len(tasks)}] model={task[0]} ratio={task[3]:g} "
                f"dataset={task[1]} lookback={task[2]}",
                flush=True,
            )
        return 0

    source = LocalDataSource(repo_root=REPO_ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []

    for index, (model_id, dataset_name, lookback, ratio) in enumerate(tasks, start=1):
        stage = "load"
        try:
            model_config = config["models"][model_id]
            training = _resolve_training_config(
                common=config["common"],
                model_config=model_config,
                base_dataset=dataset_name,
            )
            training.pop("device", None)

            variant = source.resolve(
                VariantQuery(
                    base_dataset=dataset_name,
                    source_type="preprocess_missing",
                    missing_type=MISSING_TYPE,
                    missing_ratio=ratio,
                    imputation_method=IMPUTATION_METHOD,
                )
            )
            input_dataset = source.load_resolved(variant)
            clean_dataset = source.load_resolved(source.resolve_clean(dataset_name))
            if input_dataset.feature_names != clean_dataset.feature_names:
                raise ValueError(
                    f"Feature mismatch: input={input_dataset.feature_names}, "
                    f"clean={clean_dataset.feature_names}"
                )
            target_channel = input_dataset.num_features - 1
            target_feature = input_dataset.feature_names[target_channel]
            checkpoint = checkpoint_path(
                CHECKPOINT_ROOT,
                model_id=model_id,
                base_dataset=dataset_name,
                lookback=lookback,
                horizon=HORIZON,
                seed=seed,
                imputation_method=IMPUTATION_METHOD,
                missing_ratio=ratio,
                missing_type=MISSING_TYPE,
            )
            metadata = checkpoint.with_suffix(".json")
            history = checkpoint.with_suffix(".history.csv")
            complete = (
                checkpoint.is_file()
                and checkpoint.stat().st_size > 0
                and metadata.is_file()
                and history.is_file()
            )
            print(
                f"[{index}/{len(tasks)}] model={model_id} dataset={dataset_name} "
                f"lookback={lookback} ratio={ratio:g} target={target_feature!r} "
                f"batch={training['batch_size']}",
                flush=True,
            )
            stage = "train"
            if args.overwrite or not complete:
                train_forecaster(
                    model_id=model_id,
                    values=input_dataset.values,
                    base_dataset=dataset_name,
                    lookback=lookback,
                    horizon=HORIZON,
                    seed=seed,
                    split=protocol["split"],
                    training=training,
                    checkpoint_root=CHECKPOINT_ROOT,
                    manifest_path=MANIFEST_PATH,
                    device=args.device,
                    imputation_method=IMPUTATION_METHOD,
                    missing_ratio=ratio,
                    missing_type=MISSING_TYPE,
                    target_channel=target_channel,
                )
            else:
                print(f"skip existing checkpoint={checkpoint}", flush=True)

            _release_cuda(args.device)
            stage = "test"
            model = get_forecaster(
                model_id,
                checkpoint_path=checkpoint,
                device=args.device,
            )
            evaluation = evaluate_rolling_forecast(
                model=model,
                values=input_dataset.values,
                ground_truth_values=clean_dataset.values,
                lookback=lookback,
                horizon=HORIZON,
                train_ratio=float(protocol["split"]["train_ratio"]),
                val_ratio=float(protocol["split"]["val_ratio"]),
                test_ratio=float(protocol["split"]["test_ratio"]),
                stride=args.stride,
                max_windows=args.max_windows,
                normalize=True,
                target_channel=target_channel,
            )
            results.append(
                {
                    "model_id": model_id,
                    "dataset": dataset_name,
                    "lookback": lookback,
                    "missing_ratio": ratio,
                    "target_channel": target_channel,
                    "target_feature": target_feature,
                    "mse": evaluation.mse,
                    "mae": evaluation.mae,
                    "rolling_window_count": evaluation.window_count,
                    "checkpoint_path": str(checkpoint),
                }
            )
            print(
                f"RESULT model={model_id} dataset={dataset_name} "
                f"lookback={lookback} ratio={ratio:g} "
                f"mse={evaluation.mse:.6f} mae={evaluation.mae:.6f} "
                f"windows={evaluation.window_count}",
                flush=True,
            )
            del model
            _release_cuda(args.device)
        except Exception as exc:  # keep the 256-task run progressing
            failure = {
                "model_id": model_id,
                "dataset": dataset_name,
                "lookback": lookback,
                "missing_ratio": ratio,
                "stage": stage,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            failures.append(failure)
            print(
                "FAILED " + " ".join(f"{key}={value}" for key, value in failure.items()),
                flush=True,
            )
            _release_cuda(args.device)
        finally:
            _write_outputs(results, failures)

    _collect_histories()
    result_df = pd.DataFrame(results)
    print("=" * 80, flush=True)
    print(
        f"finished success={len(results)} failed={len(failures)} total={len(tasks)}",
        flush=True,
    )
    if not result_df.empty:
        print(
            f"FINAL_AVERAGE mse={result_df['mse'].mean():.6f} "
            f"mae={result_df['mae'].mean():.6f}",
            flush=True,
        )
    print(f"test_metrics={RESULTS_PATH}", flush=True)
    print(f"test_summary={SUMMARY_PATH}", flush=True)
    print(f"epoch_history={HISTORY_PATH}", flush=True)
    print(f"failures={FAILURES_PATH}", flush=True)
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
