from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from ts_missing_benchmark.data.csv_loader import load_benchmark_csv
from ts_missing_benchmark.data.split import split_by_ratio
from ts_missing_benchmark.data.windowing import create_windows
from ts_missing_benchmark.evaluation.metrics import (
    mae,
    mape,
    masked_mae,
    masked_rmse,
    mse,
    rmse,
)
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL
from ts_missing_benchmark.forecasting.naive import LastValueForecaster
from ts_missing_benchmark.imputation.simple_imputers import get_imputer
from ts_missing_benchmark.missing.mask_generator import (
    apply_benchmark_missingness,
)
from ts_missing_benchmark.missing.protocol import resolve_single_missingness_config


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str = "configs/ett_hour_sanity.yaml") -> None:
    config = load_config(config_path)

    seed = int(config["seed"])
    missingness_config = resolve_single_missingness_config(config)

    csv_path = config["data"]["csv_path"]
    time_col = config["data"]["time_col"]
    mode = config["data"]["mode"]

    if mode == "univariate":
        dataset = load_benchmark_csv(
            csv_path=csv_path,
            schema="wide",
            time_col=time_col,
            feature_columns=[config["data"]["target_col"]],
        )
    elif mode == "long_univariate":
        dataset = load_benchmark_csv(
            csv_path=csv_path,
            schema="long",
            time_col=time_col,
            value_col=config["data"]["value_col"],
            series_id_col=config["data"]["series_id_col"],
        ).select_features([config["data"]["series_id_value"]])
    elif mode == "multivariate":
        dataset = load_benchmark_csv(
            csv_path=csv_path,
            schema="wide",
            time_col=time_col,
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    full_data = dataset.values
    original_missing_mask = dataset.original_missing_mask

    train_ratio = float(config["split"]["train_ratio"])
    val_ratio = float(config["split"]["val_ratio"])
    test_ratio = float(config["split"]["test_ratio"])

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

    imputer_name = config["imputation"]["method"]

    lookback = int(config["forecast"]["lookback"])
    horizon = int(config["forecast"]["horizon"])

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
            "No valid forecasting windows remain after excluding raw missing "
            "future targets."
        )

    history_windows_clean = history_windows_clean[valid_target_window_mask]
    target_windows = target_windows[valid_target_window_mask]
    history_original_missing_windows = history_original_missing_windows[valid_target_window_mask]

    missingness_artifacts = apply_benchmark_missingness(
        history_windows=history_windows_clean,
        original_missing_mask=history_original_missing_windows,
        config=missingness_config,
        base_seed=seed,
        audit_key=(
            f"real_data|dataset={Path(csv_path).as_posix()}|mode={mode}|"
            f"lookback={lookback}|horizon={horizon}|missingness={missingness_config.to_dict()}"
        ),
    )

    imputer = get_imputer(imputer_name)
    imputed_history = imputer.impute(missingness_artifacts.masked_history)

    imputation_results = {
        "masked_mae": masked_mae(
            history_windows_clean,
            imputed_history,
            missingness_artifacts.injected_missing_mask,
        ),
        "masked_rmse": masked_rmse(
            history_windows_clean,
            imputed_history,
            missingness_artifacts.injected_missing_mask,
        ),
    }
    X = imputed_history
    y = target_windows

    forecaster = LastValueForecaster()
    y_pred = forecaster.predict(X, horizon=horizon)

    forecasting_results = {
        "mae": mae(y, y_pred),
        "mse": mse(y, y_pred),
        "rmse": rmse(y, y_pred),
        "mape": mape(y, y_pred),
    }

    save_dir = Path(config["output"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    file_name = config["output"]["file_name"]

    results = {
        "seed": seed,
        "dataset_path": csv_path,
        "mode": mode,
        "train_length": len(train_data),
        "val_length": len(val_data),
        "test_length": len(test_data),
        "dropped_target_windows_due_to_raw_missing": int((~valid_target_window_mask).sum()),
        "evaluated_window_count": int(len(y)),
        "missing_mechanism": missingness_config.missing_type,
        "missing_ratio": missingness_config.missing_ratio,
        "imputer": imputer_name,
        "protocol_type": FIXED_IMPUTER_PROTOCOL,
        "lookback": lookback,
        "horizon": horizon,
        "missingness": missingness_artifacts.audit,
        "imputation": imputation_results,
        "forecasting": forecasting_results,
    }

    result_path = save_dir / file_name
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("===== Real Data Sanity Check Finished =====")
    print(json.dumps(results, indent=2))
    print(f"Saved to: {result_path}")


if __name__ == "__main__":
    main()