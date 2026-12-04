from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def mape_is_valid(y_true: np.ndarray) -> bool:
    return bool(np.all(np.abs(y_true) > 0.0))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not mape_is_valid(y_true):
        return float("nan")
    return float(np.mean(np.abs((y_true - y_pred) / np.abs(y_true))) * 100.0)


def masked_mae(original: np.ndarray, imputed: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs(original[mask] - imputed[mask])))


def masked_rmse(original: np.ndarray, imputed: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return 0.0
    return float(np.sqrt(np.mean((original[mask] - imputed[mask]) ** 2)))