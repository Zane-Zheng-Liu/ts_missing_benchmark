"""Train and evaluate PatchTST on one EXP-5 multivariate-to-single setting.

Inputs use every feature; training loss and evaluation metrics use only the
last numeric CSV feature. Checkpoints are isolated from the main M-to-M runs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ts_missing_benchmark.data.data_source import LocalDataSource, VariantQuery
from ts_missing_benchmark.evaluation.rolling_forecast import evaluate_rolling_forecast
from ts_missing_benchmark.forecasting.registry import get_forecaster
from ts_missing_benchmark.training.forecasting import checkpoint_path, train_forecaster

CONFIG_PATH = REPO_ROOT / "config" / "model_training.yaml"
OUTPUT_PATH = (
    REPO_ROOT
    / "outputs"
    / "benchmark_results"
    / "exp5_ms_patchtst_ratio_0.3_results.csv"
)
CHECKPOINT_ROOT = REPO_ROOT / "checkpoints" / "forecasting_ms"
MANIFEST_PATH = REPO_ROOT / "checkpoints" / "forecasting_ms_manifest.csv"
DATASETS = ["ETTm1", "electricity", "weather", "exchange_rate"]
LOOKBACKS = [96, 336]
HORIZON = 96
MISSING_RATIO = 0.3
MISSING_TYPE = "subsequence_missing"
IMPUTATION_METHOD = "Zero"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    protocol = config["training_protocol"]
    training = {**config["common"], **config["models"]["patchtst"]}
    for key in ("backend", "train", "pretrained_checkpoint", "repo_root", "config"):
        training.pop(key, None)
    training.pop("device", None)

    source = LocalDataSource(repo_root=REPO_ROOT)
    tasks = [(dataset, lookback) for dataset in DATASETS for lookback in LOOKBACKS]
    print(
        "protocol=multivariate-to-single model=patchtst "
        f"target_policy=last_numeric_column ratio={MISSING_RATIO} "
        f"tasks={len(tasks)} device={args.device}",
        flush=True,
    )
    if args.dry_run:
        for dataset, lookback in tasks:
            print(f"would_run dataset={dataset} lookback={lookback}", flush=True)
        return 0

    results: list[dict[str, object]] = []
    for index, (dataset_name, lookback) in enumerate(tasks, start=1):
        variant = source.resolve(
            VariantQuery(
                base_dataset=dataset_name,
                source_type="preprocess_missing",
                missing_type=MISSING_TYPE,
                missing_ratio=MISSING_RATIO,
                imputation_method=IMPUTATION_METHOD,
            )
        )
        input_dataset = source.load_resolved(variant)
        clean_dataset = source.load_resolved(source.resolve_clean(dataset_name))
        if input_dataset.feature_names != clean_dataset.feature_names:
            raise ValueError(
                f"Feature mismatch for {dataset_name}: "
                f"input={input_dataset.feature_names}, clean={clean_dataset.feature_names}"
            )
        target_channel = input_dataset.num_features - 1
        target_feature = input_dataset.feature_names[target_channel]
        checkpoint = checkpoint_path(
            CHECKPOINT_ROOT,
            model_id="patchtst",
            base_dataset=dataset_name,
            lookback=lookback,
            horizon=HORIZON,
            seed=int(protocol["seed"]),
            imputation_method=IMPUTATION_METHOD,
            missing_ratio=MISSING_RATIO,
            missing_type=MISSING_TYPE,
        )
        metadata = checkpoint.with_suffix(".json")
        if args.overwrite or not (checkpoint.is_file() and metadata.is_file()):
            print(
                f"[{index}/{len(tasks)}] train dataset={dataset_name} "
                f"lookback={lookback} target={target_feature!r}",
                flush=True,
            )
            train_forecaster(
                model_id="patchtst",
                values=input_dataset.values,
                base_dataset=dataset_name,
                lookback=lookback,
                horizon=HORIZON,
                seed=int(protocol["seed"]),
                split=protocol["split"],
                training=training,
                checkpoint_root=CHECKPOINT_ROOT,
                manifest_path=MANIFEST_PATH,
                device=args.device,
                imputation_method=IMPUTATION_METHOD,
                missing_ratio=MISSING_RATIO,
                missing_type=MISSING_TYPE,
                target_channel=target_channel,
            )
        else:
            print(
                f"[{index}/{len(tasks)}] skip existing checkpoint={checkpoint}",
                flush=True,
            )

        if str(args.device).startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
        model = get_forecaster(
            "patchtst",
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
        row = {
            "dataset": dataset_name,
            "lookback": lookback,
            "missing_ratio": MISSING_RATIO,
            "target_channel": target_channel,
            "target_feature": target_feature,
            "mse": evaluation.mse,
            "mae": evaluation.mae,
            "rolling_window_count": evaluation.window_count,
            "checkpoint_path": str(checkpoint),
        }
        results.append(row)
        pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
        print(
            f"[{index}/{len(tasks)}] RESULT dataset={dataset_name} "
            f"lookback={lookback} target={target_feature!r} "
            f"mse={evaluation.mse:.6f} mae={evaluation.mae:.6f} "
            f"windows={evaluation.window_count}",
            flush=True,
        )

    result_df = pd.DataFrame(results)
    mean_mse = float(result_df["mse"].mean())
    mean_mae = float(result_df["mae"].mean())
    average = {
        "dataset": "AVERAGE",
        "lookback": "",
        "missing_ratio": MISSING_RATIO,
        "target_channel": "",
        "target_feature": "last_numeric_column",
        "mse": mean_mse,
        "mae": mean_mae,
        "rolling_window_count": int(result_df["rolling_window_count"].sum()),
        "checkpoint_path": "",
    }
    pd.concat([result_df, pd.DataFrame([average])], ignore_index=True).to_csv(
        OUTPUT_PATH, index=False
    )
    print("=" * 72, flush=True)
    print(result_df[["dataset", "lookback", "target_feature", "mse", "mae"]].to_string(index=False))
    print(f"FINAL_AVERAGE mse={mean_mse:.6f} mae={mean_mae:.6f}", flush=True)
    print(f"saved={OUTPUT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
