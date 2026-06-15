from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from ts_missing_benchmark.data.csv_loader import load_benchmark_csv
from ts_missing_benchmark.data.split import split_by_ratio
from ts_missing_benchmark.data.windowing import create_windows
from ts_missing_benchmark.evaluation.metrics import (
    mae,
    mape,
    mape_is_valid,
    masked_mae,
    masked_rmse,
    mse,
    rmse,
)
from ts_missing_benchmark.forecasting.base import (
    FIXED_IMPUTER_PROTOCOL,
    NATIVE_MISSING_AWARE_PROTOCOL,
    ProtocolType,
)
from ts_missing_benchmark.forecasting.registry import (
    get_forecaster,
    is_placeholder_model,
    model_supports_protocol,
)
from ts_missing_benchmark.imputation.simple_imputers import get_imputer
from ts_missing_benchmark.missing.mask_generator import apply_benchmark_missingness
from ts_missing_benchmark.missing.protocol import MissingnessConfig, resolve_missingness_grid


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_seed_list(config: dict) -> list[int]:
    seed_list = config.get("seed_list")
    if seed_list is not None:
        if not isinstance(seed_list, list) or not seed_list:
            raise ValueError("seed_list must be a non-empty list of integers.")
        return [int(seed) for seed in seed_list]

    legacy_seed = config.get("seed")
    if legacy_seed is None:
        raise ValueError("Config must define either seed_list or seed.")
    return [int(legacy_seed)]


@dataclass(frozen=True)
class ExperimentRunSpec:
    seed: int
    series_id_value: str
    missingness_config: MissingnessConfig
    protocol_type: ProtocolType
    imputer_name: str
    model_name: str


@dataclass(frozen=True)
class DatasetExecutionPlan:
    dataset_name: str
    csv_path: str
    time_col: str
    value_col: str
    series_id_col: str
    series_list: list[str]
    run_specs: list[ExperimentRunSpec]


def resolve_protocol_types(config: dict) -> list[ProtocolType]:
    raw_protocols = config.get("experiment_grid", {}).get(
        "protocols",
        [FIXED_IMPUTER_PROTOCOL],
    )
    normalized_protocols = [str(value).strip().lower() for value in raw_protocols]
    supported_protocols = {
        FIXED_IMPUTER_PROTOCOL,
        NATIVE_MISSING_AWARE_PROTOCOL,
    }
    invalid_protocols = [
        protocol for protocol in normalized_protocols if protocol not in supported_protocols
    ]
    if invalid_protocols:
        raise ValueError(
            f"Unsupported protocol types: {invalid_protocols}. "
            f"Supported values: {sorted(supported_protocols)}"
        )
    if not normalized_protocols:
        raise ValueError("experiment_grid.protocols must contain at least one protocol.")
    return normalized_protocols  # type: ignore[return-value]


def build_experiment_run_specs(
    *,
    seed_list: list[int],
    target_series_list: list[str],
    missingness_grid: list[MissingnessConfig],
    protocol_types: list[ProtocolType],
    imputers: list[str],
    models: list[str],
) -> tuple[list[ExperimentRunSpec], list[str]]:
    run_specs: list[ExperimentRunSpec] = []
    skipped_messages: list[str] = []

    for model_name in models:
        supported_protocols = {
            protocol_type
            for protocol_type in protocol_types
            if model_supports_protocol(model_name, protocol_type)
        }
        unsupported_protocols = [
            protocol_type
            for protocol_type in protocol_types
            if protocol_type not in supported_protocols
        ]
        for protocol_type in unsupported_protocols:
            skipped_messages.append(
                f"Skipping protocol {protocol_type} for model {model_name}: "
                "adapter support is not declared."
            )

        for seed in seed_list:
            for series_id_value in target_series_list:
                for missingness_config in missingness_grid:
                    if FIXED_IMPUTER_PROTOCOL in supported_protocols:
                        for imputer_name in imputers:
                            run_specs.append(
                                ExperimentRunSpec(
                                    seed=seed,
                                    series_id_value=series_id_value,
                                    missingness_config=missingness_config,
                                    protocol_type=FIXED_IMPUTER_PROTOCOL,
                                    imputer_name=imputer_name,
                                    model_name=model_name,
                                )
                            )

                    if NATIVE_MISSING_AWARE_PROTOCOL in supported_protocols:
                        run_specs.append(
                            ExperimentRunSpec(
                                seed=seed,
                                series_id_value=series_id_value,
                                missingness_config=missingness_config,
                                protocol_type=NATIVE_MISSING_AWARE_PROTOCOL,
                                imputer_name="none",
                                model_name=model_name,
                            )
                        )

    return run_specs, skipped_messages


def _prepare_test_windows(
    *,
    full_data: np.ndarray,
    original_missing_mask: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    lookback: int,
    horizon: int,
) -> dict[str, np.ndarray]:
    train_data, val_data, test_data = split_by_ratio(
        full_data,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    _, _, test_original_missing_mask = split_by_ratio(
        original_missing_mask,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    history_windows_clean, target_windows = create_windows(
        series_input=test_data,
        series_target=test_data,
        lookback=lookback,
        horizon=horizon,
    )
    history_original_missing_windows, target_original_missing_windows = create_windows(
        series_input=test_original_missing_mask.astype(float),
        series_target=test_original_missing_mask.astype(float),
        lookback=lookback,
        horizon=horizon,
    )
    history_original_missing_windows = history_original_missing_windows.astype(bool)
    target_original_missing_windows = target_original_missing_windows.astype(bool)

    valid_target_window_mask = ~np.any(target_original_missing_windows, axis=(1, 2))
    if not valid_target_window_mask.any():
        raise ValueError(
            "No valid forecasting windows remain after excluding windows with "
            "raw missing values in future targets."
        )

    return {
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
        "history_windows_clean": history_windows_clean[valid_target_window_mask],
        "target_windows": target_windows[valid_target_window_mask],
        "history_original_missing_windows": history_original_missing_windows[
            valid_target_window_mask
        ],
        "valid_target_window_mask": valid_target_window_mask,
    }


def _run_protocol_i_forecasting(
    *,
    masked_history: np.ndarray,
    history_windows_clean: np.ndarray,
    injected_missing_mask: np.ndarray,
    imputer_name: str,
    model_name: str,
    horizon: int,
) -> tuple[np.ndarray, dict]:
    imputer = get_imputer(imputer_name)
    imputed_history = imputer.impute(masked_history)
    forecaster = get_forecaster(model_name)
    predictions = forecaster.predict(imputed_history, horizon=horizon)
    imputation_results = {
        "masked_mae": masked_mae(
            history_windows_clean,
            imputed_history,
            injected_missing_mask,
        ),
        "masked_rmse": masked_rmse(
            history_windows_clean,
            imputed_history,
            injected_missing_mask,
        ),
    }
    return predictions, imputation_results


def _run_protocol_ii_forecasting(
    *,
    masked_history: np.ndarray,
    combined_missing_mask: np.ndarray,
    model_name: str,
    horizon: int,
) -> tuple[np.ndarray, dict]:
    forecaster = get_forecaster(model_name)
    observed_mask = ~combined_missing_mask
    predictions = forecaster.predict(
        masked_history,
        horizon=horizon,
        input_mask=observed_mask,
    )
    imputation_results = {
        "masked_mae": None,
        "masked_rmse": None,
    }
    return predictions, imputation_results


def _build_failed_result(
    *,
    spec: ExperimentRunSpec,
    csv_path: str,
    lookback: int,
    horizon: int,
    error: Exception,
) -> dict:
    return {
        "seed": spec.seed,
        "dataset_path": csv_path,
        "mode": "long_univariate",
        "series_id": spec.series_id_value,
        "train_length": None,
        "val_length": None,
        "test_length": None,
        "dropped_target_windows_due_to_raw_missing": None,
        "evaluated_window_count": None,
        "missing_mechanism": spec.missingness_config.missing_type,
        "missing_ratio": spec.missingness_config.missing_ratio,
        "is_clean_reference": bool(spec.missingness_config.missing_ratio == 0.0),
        "imputer": spec.imputer_name,
        "model_name": spec.model_name,
        "protocol_type": spec.protocol_type,
        "lookback": lookback,
        "horizon": horizon,
        "run_status": "failed",
        "is_runnable": False,
        "is_placeholder_model": is_placeholder_model(spec.model_name),
        "error_type": type(error).__name__,
        "error_message": str(error),
        "missingness": {
            "protocol_version": spec.missingness_config.protocol_version,
            "config": spec.missingness_config.to_dict(),
        },
        "imputation": {
            "masked_mae": None,
            "masked_rmse": None,
        },
        "forecasting": {
            "mae": float("nan"),
            "mse": float("nan"),
            "rmse": float("nan"),
            "mape": float("nan"),
            "mape_is_valid": False,
        },
    }


def run_single_experiment(
    *,
    seed: int,
    csv_path: str,
    time_col: str,
    value_col: str,
    series_id_col: str,
    series_id_value: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    missingness_config: MissingnessConfig,
    protocol_type: ProtocolType,
    imputer_name: str,
    model_name: str,
    lookback: int,
    horizon: int,
) -> dict:
    experiment_started = perf_counter()
    load_started = perf_counter()
    dataset = load_benchmark_csv(
        csv_path=csv_path,
        schema="long",
        time_col=time_col,
        value_col=value_col,
        series_id_col=series_id_col,
    ).select_features([series_id_value])
    load_elapsed = perf_counter() - load_started

    full_data = dataset.values
    original_missing_mask = dataset.original_missing_mask

    preprocess_started = perf_counter()
    window_bundle = _prepare_test_windows(
        full_data=full_data,
        original_missing_mask=original_missing_mask,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        lookback=lookback,
        horizon=horizon,
    )
    train_data = window_bundle["train_data"]
    val_data = window_bundle["val_data"]
    test_data = window_bundle["test_data"]
    history_windows_clean = window_bundle["history_windows_clean"]
    target_windows = window_bundle["target_windows"]
    history_original_missing_windows = window_bundle["history_original_missing_windows"]
    valid_target_window_mask = window_bundle["valid_target_window_mask"]

    audit_key = (
        f"dataset={Path(csv_path).as_posix()}|series={series_id_value}|"
        f"split=({train_ratio},{val_ratio},{test_ratio})|"
        f"lookback={lookback}|horizon={horizon}|"
        f"missingness={missingness_config.to_dict()}"
    )
    missingness_artifacts = apply_benchmark_missingness(
        history_windows=history_windows_clean,
        original_missing_mask=history_original_missing_windows,
        config=missingness_config,
        base_seed=seed,
        audit_key=audit_key,
    )
    preprocess_elapsed = perf_counter() - preprocess_started

    forecasting_started = perf_counter()
    if protocol_type == FIXED_IMPUTER_PROTOCOL:
        y_pred, imputation_results = _run_protocol_i_forecasting(
            masked_history=missingness_artifacts.masked_history,
            history_windows_clean=history_windows_clean,
            injected_missing_mask=missingness_artifacts.injected_missing_mask,
            imputer_name=imputer_name,
            model_name=model_name,
            horizon=horizon,
        )
    elif protocol_type == NATIVE_MISSING_AWARE_PROTOCOL:
        y_pred, imputation_results = _run_protocol_ii_forecasting(
            masked_history=missingness_artifacts.masked_history,
            combined_missing_mask=missingness_artifacts.combined_missing_mask,
            model_name=model_name,
            horizon=horizon,
        )
    else:
        raise ValueError(f"Unsupported protocol type: {protocol_type}")
    forecasting_elapsed = perf_counter() - forecasting_started

    forecasting_results = {
        "mae": mae(target_windows, y_pred),
        "mse": mse(target_windows, y_pred),
        "rmse": rmse(target_windows, y_pred),
        "mape": mape(target_windows, y_pred),
        "mape_is_valid": mape_is_valid(target_windows),
    }

    return {
        "seed": seed,
        "dataset_path": csv_path,
        "mode": "long_univariate",
        "series_id": series_id_value,
        "train_length": len(train_data),
        "val_length": len(val_data),
        "test_length": len(test_data),
        "dropped_target_windows_due_to_raw_missing": int((~valid_target_window_mask).sum()),
        "evaluated_window_count": int(len(target_windows)),
        "missing_mechanism": missingness_config.missing_type,
        "missing_ratio": missingness_config.missing_ratio,
        "is_clean_reference": bool(missingness_config.missing_ratio == 0.0),
        "imputer": imputer_name,
        "model_name": model_name,
        "protocol_type": protocol_type,
        "lookback": lookback,
        "horizon": horizon,
        "run_status": "success",
        "is_runnable": True,
        "is_placeholder_model": is_placeholder_model(model_name),
        "error_type": None,
        "error_message": None,
        "timing": {
            "data_loading_sec": load_elapsed,
            "preprocessing_sec": preprocess_elapsed,
            "forecasting_sec": forecasting_elapsed,
            "total_experiment_sec": perf_counter() - experiment_started,
        },
        "missingness": missingness_artifacts.audit,
        "imputation": imputation_results,
        "forecasting": forecasting_results,
    }


def run_experiment_grid(config_path: str = "configs/experiment_grid.yaml") -> list[dict]:
    config = load_config(config_path)

    seed_list = resolve_seed_list(config)

    csv_path = config["data"]["csv_path"]
    time_col = config["data"]["time_col"]
    value_col = config["data"]["value_col"]
    series_id_col = config["data"]["series_id_col"]
    target_series_list = config["data"]["target_series_list"]

    train_ratio = float(config["split"]["train_ratio"])
    val_ratio = float(config["split"]["val_ratio"])
    test_ratio = float(config["split"]["test_ratio"])

    imputers = config["experiment_grid"]["imputers"]
    protocol_types = resolve_protocol_types(config)
    missingness_grid = resolve_missingness_grid(config)

    lookback = int(config["forecast"]["lookback"])
    horizon = int(config["forecast"]["horizon"])

    models = config["experiment_grid"].get("models")
    if models is None:
        legacy_model = config.get("model", {}).get("name")
        models = [str(legacy_model).strip().lower()] if legacy_model is not None else ["last_value"]
    else:
        models = [str(model).strip().lower() for model in models]
        if not models:
            raise ValueError("experiment_grid.models must contain at least one model name.")

    run_specs, skipped_messages = build_experiment_run_specs(
        seed_list=seed_list,
        target_series_list=target_series_list,
        missingness_grid=missingness_grid,
        protocol_types=protocol_types,
        imputers=imputers,
        models=models,
    )
    for message in skipped_messages:
        print(message)

    results = []
    total_runs = len(run_specs)
    if total_runs == 0:
        raise ValueError(
            "No runnable experiment jobs were produced. Check model protocol support "
            "and experiment_grid.protocols."
        )
    current_run = 0

    for spec in run_specs:
        current_run += 1
        print(
            f"[{current_run}/{total_runs}] "
            f"seed={spec.seed}, series={spec.series_id_value}, "
            f"ratio={spec.missingness_config.missing_ratio}, "
            f"mechanism={spec.missingness_config.missing_type}, "
            f"protocol={spec.protocol_type}, imputer={spec.imputer_name}, "
            f"model={spec.model_name}"
        )

        task_started = perf_counter()
        try:
            result = run_single_experiment(
                seed=spec.seed,
                csv_path=csv_path,
                time_col=time_col,
                value_col=value_col,
                series_id_col=series_id_col,
                series_id_value=spec.series_id_value,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                missingness_config=spec.missingness_config,
                protocol_type=spec.protocol_type,
                imputer_name=spec.imputer_name,
                model_name=spec.model_name,
                lookback=lookback,
                horizon=horizon,
            )
        except Exception as exc:
            print(
                f"Run failed for model={spec.model_name}, protocol={spec.protocol_type}, "
                f"series={spec.series_id_value}, seed={spec.seed}: {type(exc).__name__}: {exc}"
            )
            result = _build_failed_result(
                spec=spec,
                csv_path=csv_path,
                lookback=lookback,
                horizon=horizon,
                error=exc,
            )
            result["timing"] = {
                "data_loading_sec": None,
                "preprocessing_sec": None,
                "forecasting_sec": None,
                "total_experiment_sec": perf_counter() - task_started,
            }

        results.append(result)

    return results


def _resolve_series_from_dataset(
    *,
    csv_path: str,
    series_id_col: str,
    selection: dict,
) -> list[str]:
    strategy = str(selection.get("strategy", "explicit")).strip().lower()
    if strategy == "explicit":
        series_list = selection.get("series_list", [])
        if not series_list:
            raise ValueError(
                f"Dataset {csv_path} uses explicit series selection but series_list is empty."
            )
        return [str(series).strip() for series in series_list]

    if strategy in {"first_n", "all"}:
        if strategy == "first_n":
            n = int(selection.get("n", 1))
            if n <= 0:
                raise ValueError("series_selection.n must be > 0 for first_n strategy.")
        else:
            n = None

        df = pd.read_csv(csv_path, usecols=[series_id_col])
        normalized = (
            df[series_id_col]
            .astype(str)
            .str.strip()
            .replace("", np.nan)
            .dropna()
            .drop_duplicates()
            .tolist()
        )
        if not normalized:
            raise ValueError(
                f"No usable series IDs were found in column {series_id_col!r} of {csv_path}."
            )
        return normalized if n is None else normalized[:n]

    raise ValueError(
        f"Unsupported series selection strategy: {strategy}. "
        "Supported strategies: explicit, first_n, all."
    )


def run_benchmark_v0_1(config_path: str) -> tuple[list[dict], dict]:
    """
    Execute benchmark runs using the frozen benchmark_run_schema_v0.1 config.
    """
    config = load_config(config_path)
    plan = build_benchmark_plan_v0_1(config_path=config_path, _config=config)
    schema = config.get("benchmark_run_schema", {})
    schema_version = str(schema.get("version", "")).strip()
    if schema_version != "benchmark_run_schema_v0.1":
        raise ValueError(
            "run_benchmark_v0_1 expects benchmark_run_schema.version="
            "'benchmark_run_schema_v0.1'."
        )

    run_profile = plan["run_profile"]
    formal_run = plan["formal_benchmark"]
    seed_list = plan["seed_list"]
    progress_every_n = int(config.get("run", {}).get("progress_every_n", 1))
    if progress_every_n <= 0:
        raise ValueError("run.progress_every_n must be a positive integer.")

    split_cfg = config["split"]
    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])
    test_ratio = float(split_cfg["test_ratio"])

    forecast_cfg = config["forecast"]
    lookback = int(forecast_cfg["lookback"])
    horizon = int(forecast_cfg["horizon"])

    missingness_grid = plan["missingness_grid"]
    protocol_types = plan["selected_protocols"]
    imputers = plan["selected_imputers"]
    selected_models = plan["selected_models"]

    official_models = set(plan["official_runnable_models"])
    placeholder_models = set(plan["placeholder_models"])
    excluded_future_models = plan["excluded_future_models"]
    dataset_plans: list[DatasetExecutionPlan] = plan["dataset_plans"]

    total_runs = int(plan["total_runs"])
    print(
        f"[benchmark-plan] total_runs={total_runs}, datasets={len(dataset_plans)}, "
        f"models={selected_models}, imputers={imputers}, protocols={protocol_types}"
    )
    results: list[dict] = []
    skipped_messages = plan["skipped_messages"]
    task_idx = 0
    run_loop_started = perf_counter()
    for dataset_plan in dataset_plans:
        dataset_name = dataset_plan.dataset_name
        csv_path = dataset_plan.csv_path
        time_col = dataset_plan.time_col
        value_col = dataset_plan.value_col
        series_id_col = dataset_plan.series_id_col
        run_specs = dataset_plan.run_specs

        print(
            f"[dataset] name={dataset_name}, series={len(dataset_plan.series_list)}, "
            f"tasks={len(run_specs)}"
        )
        for spec in run_specs:
            task_idx += 1
            if task_idx == 1 or task_idx % progress_every_n == 0 or task_idx == total_runs:
                print(
                    f"[progress {task_idx}/{total_runs}] "
                    f"dataset={dataset_name}, series={spec.series_id_value}, model={spec.model_name}, "
                    f"imputer={spec.imputer_name}, protocol={spec.protocol_type}, "
                    f"missing={spec.missingness_config.missing_type}:{spec.missingness_config.missing_ratio}"
                )
            task_started = perf_counter()
            try:
                result = run_single_experiment(
                    seed=spec.seed,
                    csv_path=csv_path,
                    time_col=time_col,
                    value_col=value_col,
                    series_id_col=series_id_col,
                    series_id_value=spec.series_id_value,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    missingness_config=spec.missingness_config,
                    protocol_type=spec.protocol_type,
                    imputer_name=spec.imputer_name,
                    model_name=spec.model_name,
                    lookback=lookback,
                    horizon=horizon,
                )
                result["dataset_name"] = dataset_name
                result["run_profile"] = run_profile
                results.append(result)
                timing = result.get("timing", {})
                total_sec = float(timing.get("total_experiment_sec", 0.0))
                if total_sec >= 10.0:
                    print(
                        f"[slow-task] {task_idx}/{total_runs} "
                        f"dataset={dataset_name}, model={spec.model_name}, "
                        f"series={spec.series_id_value}, total_sec={total_sec:.2f}, "
                        f"load_sec={float(timing.get('data_loading_sec', 0.0)):.2f}, "
                        f"preprocess_sec={float(timing.get('preprocessing_sec', 0.0)):.2f}, "
                        f"forecast_sec={float(timing.get('forecasting_sec', 0.0)):.2f}"
                    )
            except Exception as exc:
                failed = _build_failed_result(
                    spec=spec,
                    csv_path=csv_path,
                    lookback=lookback,
                    horizon=horizon,
                    error=exc,
                )
                failed["timing"] = {
                    "data_loading_sec": None,
                    "preprocessing_sec": None,
                    "forecasting_sec": None,
                    "total_experiment_sec": perf_counter() - task_started,
                }
                failed["dataset_name"] = dataset_name
                failed["run_profile"] = run_profile
                results.append(failed)
                print(
                    f"[failed-task] {task_idx}/{total_runs} dataset={dataset_name}, "
                    f"series={spec.series_id_value}, model={spec.model_name}, "
                    f"imputer={spec.imputer_name}, error={type(exc).__name__}: {exc}"
                )

    metadata = {
        "schema_version": schema_version,
        "run_profile": run_profile,
        "formal_benchmark": formal_run,
        "seed_list": seed_list,
        "dataset_count": len(dataset_plans),
        "official_runnable_models": sorted(official_models),
        "placeholder_models": sorted(placeholder_models),
        "excluded_future_models": excluded_future_models,
        "selected_models": selected_models,
        "selected_protocols": protocol_types,
        "selected_imputers": imputers,
        "selected_missing_ratios": sorted({cfg.missing_ratio for cfg in missingness_grid}),
        "selected_missing_types": sorted({cfg.missing_type for cfg in missingness_grid}),
        "total_planned_runs": total_runs,
        "stage_timing_sec": {
            "experiment_loop": perf_counter() - run_loop_started,
        },
        "skipped_messages": skipped_messages,
    }
    return results, metadata


def build_benchmark_plan_v0_1(config_path: str, _config: dict | None = None) -> dict:
    """
    Build execution plan for benchmark_run_schema_v0.1 without running experiments.
    """
    config = _config if _config is not None else load_config(config_path)
    schema = config.get("benchmark_run_schema", {})
    schema_version = str(schema.get("version", "")).strip()
    if schema_version != "benchmark_run_schema_v0.1":
        raise ValueError(
            "build_benchmark_plan_v0_1 expects benchmark_run_schema.version="
            "'benchmark_run_schema_v0.1'."
        )

    run_profile = str(config["run"]["profile"]).strip()
    formal_run = bool(config["run"].get("formal_benchmark", False))
    seed_list = resolve_seed_list(config)

    missingness_grid = resolve_missingness_grid(config)
    protocol_types = resolve_protocol_types(config)
    experiment_grid = config["experiment_grid"]
    imputers = [str(name).strip().lower() for name in experiment_grid["imputers"]]
    selected_models = [str(name).strip().lower() for name in experiment_grid["models"]]

    model_cfg = config.get("models", {})
    official_models = {
        str(name).strip().lower() for name in model_cfg.get("official_runnable", [])
    }
    placeholder_models = {
        str(name).strip().lower() for name in model_cfg.get("placeholders", [])
    }
    excluded_future_models = [
        str(name).strip().lower() for name in model_cfg.get("excluded_future", [])
    ]

    unknown_models = [
        model for model in selected_models if model not in official_models | placeholder_models
    ]
    if unknown_models:
        raise ValueError(
            f"Selected models are not declared in models.official_runnable/models.placeholders: "
            f"{unknown_models}"
        )

    if formal_run:
        placeholder_in_selection = [m for m in selected_models if m in placeholder_models]
        if placeholder_in_selection:
            raise ValueError(
                "Formal benchmark runs cannot include placeholder models: "
                f"{placeholder_in_selection}"
            )
        not_official = [m for m in selected_models if m not in official_models]
        if not_official:
            raise ValueError(
                "Formal benchmark runs must use models declared in models.official_runnable only. "
                f"Invalid models: {not_official}"
            )

    dataset_specs = config["datasets"]
    if not dataset_specs:
        raise ValueError("datasets list is empty.")

    dataset_plans: list[DatasetExecutionPlan] = []
    skipped_messages: list[str] = []
    total_runs = 0
    for dataset_cfg in dataset_specs:
        dataset_name = str(dataset_cfg["name"]).strip()
        csv_path = str(dataset_cfg["csv_path"])
        time_col = str(dataset_cfg.get("time_col", "date"))
        value_col = str(dataset_cfg.get("value_col", "data"))
        series_id_col = str(dataset_cfg.get("series_id_col", "cols"))

        series_selection_cfg = dataset_cfg.get("series_selection", {"strategy": "all"})
        target_series_list = _resolve_series_from_dataset(
            csv_path=csv_path,
            series_id_col=series_id_col,
            selection=series_selection_cfg,
        )

        run_specs, dataset_skips = build_experiment_run_specs(
            seed_list=seed_list,
            target_series_list=target_series_list,
            missingness_grid=missingness_grid,
            protocol_types=protocol_types,
            imputers=imputers,
            models=selected_models,
        )
        skipped_messages.extend(f"[{dataset_name}] {msg}" for msg in dataset_skips)
        dataset_plans.append(
            DatasetExecutionPlan(
                dataset_name=dataset_name,
                csv_path=csv_path,
                time_col=time_col,
                value_col=value_col,
                series_id_col=series_id_col,
                series_list=target_series_list,
                run_specs=run_specs,
            )
        )
        total_runs += len(run_specs)

    return {
        "schema_version": schema_version,
        "run_profile": run_profile,
        "formal_benchmark": formal_run,
        "seed_list": seed_list,
        "selected_models": selected_models,
        "official_runnable_models": sorted(official_models),
        "placeholder_models": sorted(placeholder_models),
        "excluded_future_models": excluded_future_models,
        "selected_protocols": protocol_types,
        "selected_imputers": imputers,
        "missingness_grid": missingness_grid,
        "selected_missing_ratios": sorted({cfg.missing_ratio for cfg in missingness_grid}),
        "selected_missing_types": sorted({cfg.missing_type for cfg in missingness_grid}),
        "dataset_plans": dataset_plans,
        "dataset_count": len(dataset_plans),
        "total_runs": total_runs,
        "skipped_messages": skipped_messages,
    }