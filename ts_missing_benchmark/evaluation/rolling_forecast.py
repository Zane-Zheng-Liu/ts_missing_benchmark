from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ts_missing_benchmark.evaluation.metrics import mae, mse

# Natural-missing channels kept as model input but never scored: identifiers,
# the time index, and per-record static variables that are constant over time.
NATURAL_UNSCORED_FEATURES: dict[str, frozenset[str]] = {
    "PhysioNet2012": frozenset(
        {
            "RecordID",
            "hour",
            "In_hospital_death",
            "SAPS_I",
            "SOFA",
            "Length_of_stay",
            "Survival",
            "Age",
            "Gender",
            "Height",
            "ICUType",
            "MechVent",
        }
    ),
}


@dataclass(frozen=True)
class RollingEvalResult:
    mse: float
    mae: float
    window_count: int
    window_origins: tuple[int, ...] = ()
    window_mse: tuple[float, ...] = ()
    window_mae: tuple[float, ...] = ()
    horizon_mse: tuple[float, ...] = ()
    horizon_mae: tuple[float, ...] = ()


def _train_mean_std(
    values: np.ndarray,
    train_end: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    train_values = values[:train_end]
    mean = np.nanmean(train_values, axis=0, keepdims=True)
    std = np.nanstd(train_values, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std >= eps), std, 1.0)
    return mean, std


def _observed_mask(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values)


def _score_observed(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    mask = _observed_mask(y_true)
    if not np.any(mask):
        raise ValueError("No observed ground-truth entries in the test windows")
    return mse(y_true[mask], y_pred[mask]), mae(y_true[mask], y_pred[mask])


def _apply_norm(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (values - mean) / std


def evaluate_rolling_forecast(
    *,
    model: object,
    values: np.ndarray,
    lookback: int,
    horizon: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    stride: int = 1,
    normalize: bool = True,
    max_windows: int | None = None,
    ground_truth_values: np.ndarray | None = None,
    target_channel: int | None = None,
    record_history: bool = False,
) -> RollingEvalResult:
    """Rolling forecast evaluation.

    ``values`` is the model input history series (e.g. imputed CSV for EXP-1).
    ``ground_truth_values`` is the series used as y_true for MSE/MAE. When omitted,
    targets come from ``values``. For synthetic-missing experiments, pass the
    matching ``not_missing`` series. For natural-missing EXP-6, pass the original
    natural series; unobserved (NaN) entries are excluded from MSE/MAE.
    """
    if values.ndim != 2:
        raise ValueError(f"values must have shape (T, C), got {values.shape}")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if lookback <= 0 or horizon <= 0:
        raise ValueError("lookback and horizon must be positive")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    truth = values if ground_truth_values is None else ground_truth_values
    if truth.ndim != 2:
        raise ValueError(f"ground_truth_values must have shape (T, C), got {truth.shape}")
    if truth.shape != values.shape:
        raise ValueError(
            "ground_truth_values shape must match values shape: "
            f"values={values.shape}, ground_truth={truth.shape}"
        )
    resolved_target_channel = target_channel
    if resolved_target_channel is not None:
        resolved_target_channel = int(resolved_target_channel)
        if resolved_target_channel < 0:
            resolved_target_channel += int(values.shape[1])
        if not 0 <= resolved_target_channel < int(values.shape[1]):
            raise IndexError(
                f"target_channel={target_channel} is out of range for "
                f"{values.shape[1]} channels"
            )

    total_len = int(values.shape[0])
    train_end = int(total_len * train_ratio)
    val_end = train_end + int(total_len * val_ratio)
    test_start = val_end
    test_end = total_len

    if train_end <= 0 or test_start >= test_end:
        raise ValueError("Invalid split: empty train or test partition")

    input_values = values.astype(np.float64, copy=False)
    truth_values = truth.astype(np.float64, copy=False)
    if normalize:
        # Normalize with clean/GT train stats so MSE/MAE are vs the reference series.
        # Channels with no observed GT (input-only metadata) fall back to input
        # stats to match training normalization.
        mean, std = _train_mean_std(truth_values, train_end=train_end)
        gt_train = truth_values[:train_end]
        unobserved = ~np.isfinite(gt_train).any(axis=0, keepdims=True)
        if np.any(unobserved):
            in_mean, in_std = _train_mean_std(input_values, train_end=train_end)
            mean = np.where(unobserved, in_mean, mean)
            std = np.where(unobserved, in_std, std)
        input_values = _apply_norm(input_values, mean, std)
        truth_values = _apply_norm(truth_values, mean, std)

    y_true_windows: list[np.ndarray] = []
    y_pred_windows: list[np.ndarray] = []
    window_origins: list[int] = []
    window_mse_values: list[float] = []
    window_mae_values: list[float] = []
    evaluated = 0

    # origin is the first predicted timestamp of one rolling window.
    for origin in range(test_start, test_end - horizon + 1, stride):
        history_start = origin - lookback
        if history_start < 0:
            continue
        history = input_values[history_start:origin]
        target = truth_values[origin : origin + horizon]
        if history.shape[0] != lookback or target.shape[0] != horizon:
            continue
        x = history[np.newaxis, :, :]
        y_pred = model.predict(x, horizon=horizon)
        if y_pred.shape != (1, horizon, input_values.shape[1]):
            raise ValueError(
                "Model output shape mismatch: expected "
                f"(1, {horizon}, {input_values.shape[1]}), got {y_pred.shape}"
            )
        if resolved_target_channel is not None:
            channel_slice = slice(resolved_target_channel, resolved_target_channel + 1)
            target = target[..., channel_slice]
            y_pred = y_pred[..., channel_slice]
        y_true_windows.append(target)
        y_pred_windows.append(y_pred[0])
        if record_history:
            window_origins.append(int(origin))
            window_mask = _observed_mask(target)
            if np.any(window_mask):
                window_mse_values.append(mse(target[window_mask], y_pred[0][window_mask]))
                window_mae_values.append(mae(target[window_mask], y_pred[0][window_mask]))
            else:
                window_mse_values.append(float("nan"))
                window_mae_values.append(float("nan"))
        evaluated += 1
        if max_windows is not None and evaluated >= max_windows:
            break

    if evaluated == 0:
        raise ValueError(
            "No rolling windows evaluated. Check lookback/horizon or increase test length."
        )

    y_true = np.stack(y_true_windows, axis=0)
    y_pred = np.stack(y_pred_windows, axis=0)
    mse_value, mae_value = _score_observed(y_true, y_pred)
    horizon_mse_values: tuple[float, ...] = ()
    horizon_mae_values: tuple[float, ...] = ()
    if record_history:
        step_mse: list[float] = []
        step_mae: list[float] = []
        for step in range(horizon):
            yt = y_true[:, step, :]
            yp = y_pred[:, step, :]
            step_mask = _observed_mask(yt)
            if np.any(step_mask):
                step_mse.append(mse(yt[step_mask], yp[step_mask]))
                step_mae.append(mae(yt[step_mask], yp[step_mask]))
            else:
                step_mse.append(float("nan"))
                step_mae.append(float("nan"))
        horizon_mse_values = tuple(step_mse)
        horizon_mae_values = tuple(step_mae)
    return RollingEvalResult(
        mse=mse_value,
        mae=mae_value,
        window_count=evaluated,
        window_origins=tuple(window_origins),
        window_mse=tuple(window_mse_values),
        window_mae=tuple(window_mae_values),
        horizon_mse=horizon_mse_values,
        horizon_mae=horizon_mae_values,
    )
