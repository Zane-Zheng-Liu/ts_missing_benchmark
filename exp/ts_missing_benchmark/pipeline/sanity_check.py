from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from ts_missing_benchmark.data.windowing import create_windows
from ts_missing_benchmark.evaluation.metrics import (
    mae,
    mape,
    masked_mae,
    masked_rmse,
    mse,
    rmse,
)
from ts_missing_benchmark.forecasting.naive import LastValueForecaster
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL
from ts_missing_benchmark.imputation.simple_imputers import get_imputer
from ts_missing_benchmark.missing.mask_generator import (
    apply_benchmark_missingness,
)
from ts_missing_benchmark.missing.protocol import resolve_single_missingness_config


def generate_synthetic_series(total_length: int, num_features: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(total_length)

    series_list = []
    for feature_idx in range(num_features):
        trend = 0.01 * t
        seasonal = 2.0 * np.sin(2 * np.pi * t / 24 + feature_idx)
        noise = rng.normal(loc=0.0, scale=0.3, size=total_length)
        series = trend + seasonal + noise
        series_list.append(series)

    data = np.stack(series_list, axis=1)
    return data.astype(float)


def load_config(config_path: str | Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str = "configs/sanity_check.yaml") -> None:
    config = load_config(config_path)

    seed = int(config["seed"])
    total_length = int(config["data"]["total_length"])
    num_features = int(config["data"]["num_features"])
    missingness_config = resolve_single_missingness_config(config)

    imputer_name = config["imputation"]["method"]

    lookback = int(config["forecast"]["lookback"])
    horizon = int(config["forecast"]["horizon"])

    save_dir = Path(config["output"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1) generate clean data
    clean_data = generate_synthetic_series(
        total_length=total_length,
        num_features=num_features,
        seed=seed,
    )

    history_windows_clean, target_windows = create_windows(
        series_input=clean_data,
        series_target=clean_data,
        lookback=lookback,
        horizon=horizon,
    )
    original_history_missing = np.zeros_like(history_windows_clean, dtype=bool)
    missingness_artifacts = apply_benchmark_missingness(
        history_windows=history_windows_clean,
        original_missing_mask=original_history_missing,
        config=missingness_config,
        base_seed=seed,
        audit_key=(
            f"synthetic|seed={seed}|length={total_length}|features={num_features}|"
            f"lookback={lookback}|horizon={horizon}|"
            f"missingness={missingness_config.to_dict()}"
        ),
    )

    # 3) impute only the history window
    imputer = get_imputer(imputer_name)
    imputed_history = imputer.impute(missingness_artifacts.masked_history)

    # 4) evaluate imputation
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

    # 6) naive forecasting
    forecaster = LastValueForecaster()
    y_pred = forecaster.predict(X, horizon=horizon)

    forecasting_results = {
        "mae": mae(y, y_pred),
        "mse": mse(y, y_pred),
        "rmse": rmse(y, y_pred),
        "mape": mape(y, y_pred),
    }

    results = {
        "seed": seed,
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

    result_path = save_dir / "sanity_check_results.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("===== Sanity Check Finished =====")
    print(json.dumps(results, indent=2))
    print(f"Saved to: {result_path}")


if __name__ == "__main__":
    main()