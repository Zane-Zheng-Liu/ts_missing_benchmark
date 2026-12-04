"""Evaluate run-list entries with rolling forecast (no training)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ts_missing_benchmark.data.data_source import LocalDataSource, VariantQuery
from ts_missing_benchmark.evaluation.rolling_forecast import (
    NATURAL_UNSCORED_FEATURES,
    evaluate_rolling_forecast,
)
from ts_missing_benchmark.forecasting.checkpoints import resolve_checkpoint
from ts_missing_benchmark.forecasting.registry import get_forecaster
from ts_missing_benchmark.training import MANIFEST_TRAINED_MODELS

DEFAULT_CONFIG = REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml"
DEFAULT_RUN_LIST = REPO_ROOT / "outputs" / "benchmark_run_lists" / "missing_forecasting_runs.csv"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "benchmark_results" / "mixlinear_eval_results.csv"


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _is_natural_source(source_type: str) -> bool:
    return source_type in {"natural_missing", "natural_missing_imputed"}


def _coerce_missing_ratio(value: object, source_type: str) -> float | str | None:
    if source_type in {"not_missing", "natural_missing", "natural_missing_imputed"}:
        return None
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    if text.lower() == "natural":
        return None
    return float(text)


def _coerce_missing_type(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    return text


def _coerce_imputation(value: object, source_type: str) -> str | None:
    if source_type in {"not_missing", "natural_missing"}:
        return None
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    return text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one model over run-list rows using rolling forecast."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-list", type=Path, default=DEFAULT_RUN_LIST)
    parser.add_argument("--model-id", default="mixlinear")
    parser.add_argument(
        "--only-rq2",
        action="store_true",
        help="Only evaluate EXP-1 imputation impact and the shared EXP-2 clean baseline.",
    )
    parser.add_argument(
        "--rq-ids",
        nargs="*",
        default=None,
        help="Optional explicit research_question filter list.",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Optional cap for bounded evaluation runs.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="Optional cap for rolling windows per run (quick debug).",
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--allow-eval-repair",
        action="store_true",
        help="Allow script-local repair for duplicated timestamps / residual NaN (does not modify source CSV).",
    )
    parser.add_argument(
        "--allow-untrained",
        action="store_true",
        help="Allow random initialization when no checkpoint is registered (debug only).",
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
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _repair_nan_values(values: np.ndarray) -> tuple[np.ndarray, int]:
    nan_count = int(np.isnan(values).sum())
    if nan_count == 0:
        return values, 0
    repaired = pd.DataFrame(values).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    return repaired, nan_count


def _load_values_with_fallback(
    source: LocalDataSource,
    query: VariantQuery,
    *,
    allow_eval_repair: bool,
) -> tuple[np.ndarray, tuple[str, ...], str, int]:
    if not allow_eval_repair:
        dataset = source.load(query)
        return dataset.values, dataset.feature_names, "strict", 0

    try:
        dataset = source.load(query)
        values = dataset.values
        repaired, repaired_nan_count = _repair_nan_values(values)
        mode = "strict" if repaired_nan_count == 0 else "strict_with_nan_repair"
        return repaired, dataset.feature_names, mode, repaired_nan_count
    except ValueError as exc:
        if "duplicated timestamps" not in str(exc):
            raise
        resolved = source.resolve(query)
        raw_df = pd.read_csv(resolved.file_path)
        raw_df.columns = raw_df.columns.astype(str).str.strip()
        if resolved.time_col not in raw_df.columns:
            raise
        time_series = pd.to_datetime(raw_df[resolved.time_col], errors="coerce")
        value_cols = [col for col in raw_df.columns if col != resolved.time_col]
        value_df = raw_df[value_cols].apply(pd.to_numeric, errors="coerce")
        value_df.index = time_series
        value_df = value_df[~value_df.index.isna()]
        grouped = value_df.groupby(level=0, sort=True).mean()
        values = grouped.to_numpy(dtype=np.float64, copy=False)
        repaired, repaired_nan_count = _repair_nan_values(values)
        return repaired, tuple(grouped.columns.astype(str)), "duplicate_timestamp_repair", repaired_nan_count


def _align_reference_to_input(
    *,
    input_values: np.ndarray,
    input_feature_names: tuple[str, ...],
    reference,
) -> np.ndarray:
    """Align a loaded series to the model input channel order.

    Extra input-only columns (e.g. Human_Activity sequence/activity kept in a
    SAITS CSV) become NaN in y_true and are excluded from MSE/MAE.
    """
    ref_values = reference.values
    ref_names = tuple(reference.feature_names)
    if ref_names == input_feature_names and ref_values.shape == input_values.shape:
        return ref_values
    if ref_values.shape[0] != input_values.shape[0]:
        raise ValueError(
            "Ground-truth length mismatch: "
            f"input={input_values.shape}, reference={ref_values.shape}."
        )
    aligned = np.full(input_values.shape, np.nan, dtype=np.float64)
    name_to_idx = {name: i for i, name in enumerate(ref_names)}
    for j, name in enumerate(input_feature_names):
        idx = name_to_idx.get(name)
        if idx is None:
            continue
        aligned[:, j] = ref_values[:, idx]
    return aligned


def _mask_unscored_features(
    ground_truth: np.ndarray,
    feature_names: tuple[str, ...],
    base_dataset: str,
) -> tuple[np.ndarray, int]:
    unscored = NATURAL_UNSCORED_FEATURES.get(base_dataset, frozenset())
    columns = [j for j, name in enumerate(feature_names) if name in unscored]
    if columns:
        ground_truth = ground_truth.copy()
        ground_truth[:, columns] = np.nan
    return ground_truth, len(feature_names) - len(columns)


def load_filtered_runs(
    *,
    run_list_path: Path,
    model_id: str,
    only_rq2: bool = False,
    rq_ids: list[str] | None = None,
    base_datasets: list[str] | None = None,
    max_runs: int | None = None,
) -> pd.DataFrame:
    run_df = pd.read_csv(run_list_path)
    run_df = run_df[run_df["model_id"].astype(str).str.lower() == model_id.lower()]
    if only_rq2:
        run_df = run_df[run_df["research_question"].isin(["exp_1", "exp_2"])]
    if rq_ids:
        run_df = run_df[run_df["research_question"].isin(rq_ids)]
    if base_datasets:
        normalized = {str(name).strip() for name in base_datasets if str(name).strip()}
        run_df = run_df[run_df["base_dataset"].isin(normalized)]
    if max_runs is not None:
        run_df = run_df.head(max_runs)
    if run_df.empty:
        raise ValueError("No runs matched filter conditions.")
    return run_df.reset_index(drop=True)


def _run_metadata(row: pd.Series, *, target_channel: int | None) -> dict[str, object]:
    return {
        "research_question": row["research_question"],
        "model_id": row["model_id"],
        "dataset_display_name": row["dataset_display_name"],
        "base_dataset": row["base_dataset"],
        "missing_scenario": row["missing_scenario"],
        "missing_ratio": row["missing_ratio"],
        "registry_missing_type": row["registry_missing_type"],
        "imputation_method": row["imputation_method"],
        "registry_imputation_method": row["registry_imputation_method"],
        "lookback": int(row["lookback"]),
        "forecast_length": int(row["forecast_length"]),
        "seed": int(row["seed"]),
        "target_channel": "" if target_channel is None else int(target_channel),
    }


def _window_history_rows(
    row: pd.Series,
    eval_result: object,
    *,
    target_channel: int | None,
) -> list[dict[str, object]]:
    if not eval_result.window_mse:
        return []
    metadata = _run_metadata(row, target_channel=target_channel)
    rows: list[dict[str, object]] = []
    for window_idx, (origin, win_mse, win_mae) in enumerate(
        zip(
            eval_result.window_origins,
            eval_result.window_mse,
            eval_result.window_mae,
            strict=True,
        )
    ):
        rows.append(
            {
                **metadata,
                "window_idx": window_idx,
                "origin": int(origin),
                "mse": float(win_mse),
                "mae": float(win_mae),
            }
        )
    return rows


def _horizon_history_rows(
    row: pd.Series,
    eval_result: object,
    *,
    target_channel: int | None,
) -> list[dict[str, object]]:
    if not eval_result.horizon_mse:
        return []
    metadata = _run_metadata(row, target_channel=target_channel)
    rows: list[dict[str, object]] = []
    for step_idx, (step_mse, step_mae) in enumerate(
        zip(eval_result.horizon_mse, eval_result.horizon_mae, strict=True),
        start=1,
    ):
        rows.append(
            {
                **metadata,
                "horizon_step": step_idx,
                "mse": float(step_mse),
                "mae": float(step_mae),
            }
        )
    return rows


def evaluate_model_runs(
    *,
    config: dict,
    run_df: pd.DataFrame,
    model_id: str,
    stride: int = 1,
    allow_eval_repair: bool = False,
    max_windows: int | None = None,
    require_checkpoints: bool = False,
    target_channel: int | None = None,
    record_eval_history: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    benchmark_cfg = config["benchmark"]
    split_cfg = config.get("split", {})
    train_ratio = float(split_cfg.get("train_ratio", 0.7))
    val_ratio = float(split_cfg.get("val_ratio", 0.1))
    test_ratio = float(split_cfg.get("test_ratio", 0.2))
    normalize = bool(benchmark_cfg.get("normalization", True))
    required_metrics = [str(x).upper() for x in benchmark_cfg.get("metrics", ["MSE", "MAE"])]
    if required_metrics != ["MSE", "MAE"]:
        raise ValueError(f"Expected metrics [MSE, MAE], got {required_metrics}")
    if int(benchmark_cfg.get("forecast_length", 96)) != 96:
        raise ValueError("benchmark.forecast_length must be 96")

    source = LocalDataSource(repo_root=REPO_ROOT)
    model_cache: dict[tuple[str, int, int, int, str, str], object] = {}
    if require_checkpoints and model_id in MANIFEST_TRAINED_MODELS:
        missing_checkpoints: list[str] = []
        checkpoint_keys = run_df[
            [
                "base_dataset",
                "lookback",
                "forecast_length",
                "seed",
                "registry_source_type",
                "registry_imputation_method",
                "registry_missing_type",
                "missing_ratio",
            ]
        ].drop_duplicates()
        for row in checkpoint_keys.itertuples(index=False):
            source_type = str(row.registry_source_type).strip()
            imputation = _coerce_imputation(
                row.registry_imputation_method,
                source_type=source_type,
            )
            if source_type == "not_missing":
                imputation = None
            ratio = None if source_type == "not_missing" else row.missing_ratio
            missing_type = (
                None
                if source_type == "not_missing"
                else _coerce_missing_type(row.registry_missing_type)
            )
            checkpoint = resolve_checkpoint(
                model_id=model_id,
                base_dataset=str(row.base_dataset).strip(),
                lookback=int(row.lookback),
                horizon=int(row.forecast_length),
                seed=int(row.seed),
                imputation_method=imputation,
                missing_ratio=ratio,
                missing_type=missing_type,
            )
            if checkpoint is None or not checkpoint.is_file():
                missing_checkpoints.append(
                    f"{row.base_dataset}/type={missing_type or 'none'}/"
                    f"imp={imputation or 'none'}/"
                    f"ratio={ratio}/lb{row.lookback}/h{row.forecast_length}/seed{row.seed}"
                )
        if missing_checkpoints:
            raise FileNotFoundError(
                f"Missing {len(missing_checkpoints)} trained checkpoint(s) for {model_id}: "
                + ", ".join(missing_checkpoints[:8])
                + ". Run scripts/benchmark/train_forecasters.py first "
                "(use --experiment-ids exp_1 or exp_5 for imputed variants)."
            )
    elif require_checkpoints:
        configured_model = get_forecaster(model_id)
        configured_checkpoint = getattr(configured_model, "checkpoint_path", None)
        if configured_checkpoint is not None and not Path(configured_checkpoint).is_file():
            raise FileNotFoundError(
                f"Configured checkpoint for {model_id} does not exist: {configured_checkpoint}"
            )
    results: list[dict] = []
    window_history_rows: list[dict[str, object]] = []
    horizon_history_rows: list[dict[str, object]] = []
    total = len(run_df)

    for index, row in run_df.iterrows():
        run_started = perf_counter()
        result = {
            "research_question": row["research_question"],
            "dataset_display_name": row["dataset_display_name"],
            "base_dataset": row["base_dataset"],
            "missing_scenario": row["missing_scenario"],
            "missing_ratio": row["missing_ratio"],
            "lookback": int(row["lookback"]),
            "forecast_length": int(row["forecast_length"]),
            "seed": int(row["seed"]),
            "model_id": row["model_id"],
            "imputation_method": row["imputation_method"],
            "registry_source_type": row["registry_source_type"],
            "registry_missing_type": row["registry_missing_type"],
            "registry_imputation_method": row["registry_imputation_method"],
            "run_status": "failed",
            "error_type": "",
            "error_message": "",
            "mse": float("nan"),
            "mae": float("nan"),
            "rolling_window_count": 0,
            "load_mode": "",
            "repaired_nan_count": 0,
            "checkpoint_path": "",
            "ground_truth_source": "",
            "scored_channel_count": "",
            "target_channel": "" if target_channel is None else int(target_channel),
            "elapsed_sec": 0.0,
        }
        try:
            source_type = str(row["registry_source_type"]).strip()
            imputation_for_ckpt = _coerce_imputation(
                row.get("registry_imputation_method"),
                source_type=source_type,
            )
            # Clean baseline (EXP-2) uses checkpoints without an imputer key.
            ratio_for_ckpt = None
            missing_type_for_ckpt = None
            if source_type == "not_missing":
                imputation_for_ckpt = None
            else:
                ratio_for_ckpt = row.get("missing_ratio")
                missing_type_for_ckpt = _coerce_missing_type(row.get("registry_missing_type"))
            model_key = (
                str(row["base_dataset"]).strip(),
                int(row["lookback"]),
                int(row["forecast_length"]),
                int(row["seed"]),
                imputation_for_ckpt or "",
                "" if ratio_for_ckpt is None else str(ratio_for_ckpt),
                missing_type_for_ckpt or "",
            )
            if model_key not in model_cache:
                checkpoint = resolve_checkpoint(
                    model_id=model_id,
                    base_dataset=model_key[0],
                    lookback=model_key[1],
                    horizon=model_key[2],
                    seed=model_key[3],
                    imputation_method=imputation_for_ckpt,
                    missing_ratio=ratio_for_ckpt,
                    missing_type=missing_type_for_ckpt,
                )
                if (
                    require_checkpoints
                    and model_id in MANIFEST_TRAINED_MODELS
                    and checkpoint is None
                ):
                    raise FileNotFoundError(
                        "No trained checkpoint registered for "
                        f"{model_id}/{model_key[0]}/type={missing_type_for_ckpt or 'none'}/"
                        f"imp={imputation_for_ckpt or 'none'}/"
                        f"ratio={ratio_for_ckpt}/lookback={model_key[1]}/"
                        f"horizon={model_key[2]}/seed={model_key[3]}. "
                        "Run scripts/benchmark/train_forecasters.py first "
                        "(use --experiment-ids exp_1 / exp_3 / exp_5 for imputed variants)."
                    )
                model_cache[model_key] = (
                    get_forecaster(model_id, checkpoint_path=checkpoint)
                    if checkpoint is not None
                    else get_forecaster(model_id)
                )
            model = model_cache[model_key]
            checkpoint = resolve_checkpoint(
                model_id=model_id,
                base_dataset=model_key[0],
                lookback=model_key[1],
                horizon=model_key[2],
                seed=model_key[3],
                imputation_method=imputation_for_ckpt,
                missing_ratio=ratio_for_ckpt,
                missing_type=missing_type_for_ckpt,
            )
            result["checkpoint_path"] = str(checkpoint or "")
            result["ground_truth_source"] = "not_missing"
            query = VariantQuery(
                base_dataset=str(row["base_dataset"]).strip(),
                source_type=source_type or None,
                missing_type=_coerce_missing_type(row.get("registry_missing_type")),
                missing_ratio=_coerce_missing_ratio(row.get("missing_ratio"), source_type=source_type),
                imputation_method=_coerce_imputation(row.get("registry_imputation_method"), source_type=source_type),
            )
            values, feature_names, load_mode, repaired_nan_count = _load_values_with_fallback(
                source,
                query,
                allow_eval_repair=allow_eval_repair,
            )
            # Synthetic-missing runs score vs clean not_missing. Natural-missing
            # EXP-6 scores vs the original series; NaNs are never used as y_true.
            # Align GT channels to the input by name so extra imputed metadata
            # columns (Human_Activity sequence/activity) are scored as missing.
            ground_truth_values = None
            if _is_natural_source(source_type):
                natural = source.load_resolved(
                    source.resolve_natural(str(row["base_dataset"]).strip())
                )
                ground_truth_values = _align_reference_to_input(
                    input_values=values,
                    input_feature_names=feature_names,
                    reference=natural,
                )
                ground_truth_values, result["scored_channel_count"] = _mask_unscored_features(
                    ground_truth_values,
                    tuple(feature_names),
                    str(row["base_dataset"]).strip(),
                )
                result["ground_truth_source"] = "natural_observed"
            elif source_type and source_type != "not_missing":
                clean = source.load_resolved(source.resolve_clean(str(row["base_dataset"]).strip()))
                ground_truth_values = _align_reference_to_input(
                    input_values=values,
                    input_feature_names=feature_names,
                    reference=clean,
                )
            else:
                result["ground_truth_source"] = "same_as_input"
            eval_result = evaluate_rolling_forecast(
                model=model,
                values=values,
                lookback=int(row["lookback"]),
                horizon=int(row["forecast_length"]),
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                stride=stride,
                normalize=normalize,
                max_windows=max_windows,
                ground_truth_values=ground_truth_values,
                target_channel=target_channel,
                record_history=record_eval_history,
            )
            result["run_status"] = "success"
            result["mse"] = eval_result.mse
            result["mae"] = eval_result.mae
            result["rolling_window_count"] = eval_result.window_count
            result["load_mode"] = load_mode
            result["repaired_nan_count"] = repaired_nan_count
            if record_eval_history:
                window_history_rows.extend(
                    _window_history_rows(row, eval_result, target_channel=target_channel)
                )
                horizon_history_rows.extend(
                    _horizon_history_rows(row, eval_result, target_channel=target_channel)
                )
        except Exception as exc:
            result["error_type"] = type(exc).__name__
            result["error_message"] = str(exc)
        elapsed = perf_counter() - run_started
        result["elapsed_sec"] = round(elapsed, 4)
        results.append(result)
        if result["run_status"] == "success":
            print(
                f"[{index + 1}/{total}] ok rq={result['research_question']} "
                f"dataset={result['base_dataset']} scenario={result['missing_scenario']} "
                f"imp={result['imputation_method']} mse={result['mse']:.6f} mae={result['mae']:.6f} "
                f"windows={result['rolling_window_count']} elapsed={elapsed:.2f}s"
            )
        else:
            print(
                f"[{index + 1}/{total}] fail rq={result['research_question']} "
                f"dataset={result['base_dataset']} scenario={result['missing_scenario']} "
                f"imp={result['imputation_method']} error={result['error_type']}: {result['error_message']}"
            )
    window_history = pd.DataFrame(window_history_rows)
    horizon_history = pd.DataFrame(horizon_history_rows)
    return pd.DataFrame(results), window_history, horizon_history


def main() -> int:
    args = parse_args()
    config = _load_yaml(args.config)
    run_df = load_filtered_runs(
        run_list_path=args.run_list,
        model_id=args.model_id,
        only_rq2=args.only_rq2,
        rq_ids=args.rq_ids,
        max_runs=args.max_runs,
    )

    started = perf_counter()
    out_df, window_history, horizon_history = evaluate_model_runs(
        config=config,
        run_df=run_df,
        model_id=args.model_id,
        stride=args.stride,
        allow_eval_repair=args.allow_eval_repair,
        max_windows=args.max_windows,
        require_checkpoints=not args.allow_untrained,
        target_channel=args.target_channel,
        record_eval_history=not args.no_record_eval_history,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    if not args.no_record_eval_history:
        window_path = args.output.with_name(f"{args.output.stem}_window_history.csv")
        horizon_path = args.output.with_name(f"{args.output.stem}_horizon_history.csv")
        window_history.to_csv(window_path, index=False)
        horizon_history.to_csv(horizon_path, index=False)

    total_elapsed = perf_counter() - started
    success_df = out_df[out_df["run_status"] == "success"]
    failed_df = out_df[out_df["run_status"] == "failed"]
    print("===== Evaluation Summary =====")
    print(f"model_id: {args.model_id}")
    print(f"runs: {len(out_df)}")
    print(f"success_runs: {len(success_df)}")
    print(f"failed_runs: {len(failed_df)}")
    if len(success_df):
        print(f"mean_mse: {success_df['mse'].mean():.6f}")
        print(f"mean_mae: {success_df['mae'].mean():.6f}")
    print(f"output: {args.output}")
    if not args.no_record_eval_history:
        print(f"window_history: {args.output.with_name(f'{args.output.stem}_window_history.csv')}")
        print(f"horizon_history: {args.output.with_name(f'{args.output.stem}_horizon_history.csv')}")
    print(f"elapsed_sec: {total_elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
