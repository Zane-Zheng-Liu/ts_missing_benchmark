from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class Imputer(ABC):
    """
    Base interface for explicit imputers used in Protocol I.

    The implementation supports:
    - 2D arrays shaped (time, channels)
    - 3D arrays shaped (batch, lookback, channels)

    For 3D tensors, each history window is imputed independently so time-aware
    methods like forward fill and linear interpolation remain well-defined and do
    not leak across windows.
    """

    name: str

    def impute(self, data: np.ndarray) -> np.ndarray:
        array = np.asarray(data, dtype=float)
        if array.ndim == 2:
            return self._impute_2d(array.copy())
        if array.ndim == 3:
            windows = [self._impute_2d(window.copy()) for window in array]
            return np.stack(windows, axis=0).astype(float, copy=False)
        raise ValueError(
            f"{self.__class__.__name__} expects a 2D or 3D array, got shape {array.shape}"
        )

    @abstractmethod
    def _impute_2d(self, data: np.ndarray) -> np.ndarray:
        ...


class ZeroFillImputer(Imputer):
    name = "zero"

    def _impute_2d(self, data: np.ndarray) -> np.ndarray:
        return np.nan_to_num(data, nan=0.0)


class MeanFillImputer(Imputer):
    name = "mean"

    def _impute_2d(self, data: np.ndarray) -> np.ndarray:
        col_means = np.nanmean(data, axis=0)
        col_means = np.where(np.isnan(col_means), 0.0, col_means)
        inds = np.where(np.isnan(data))
        data[inds] = np.take(col_means, inds[1])
        return data


class ForwardFillImputer(Imputer):
    name = "forward_fill"

    def _impute_2d(self, data: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(data)
        df = df.ffill().bfill()
        return df.to_numpy(dtype=float)


class LinearInterpolationImputer(Imputer):
    name = "linear"

    def _impute_2d(self, data: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(data)
        df = df.interpolate(method="linear", limit_direction="both")
        df = df.ffill().bfill()
        return df.to_numpy(dtype=float)


def get_imputer(name: str) -> Imputer:
    normalized_name = str(name).strip().lower()
    registry = {
        "zero": ZeroFillImputer,
        "mean": MeanFillImputer,
        "forward_fill": ForwardFillImputer,
        "linear": LinearInterpolationImputer,
    }
    if normalized_name not in registry:
        raise ValueError(f"Unsupported imputer: {name}")
    return registry[normalized_name]()