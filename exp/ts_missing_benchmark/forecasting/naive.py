from __future__ import annotations

import numpy as np

from ts_missing_benchmark.forecasting.base import BaseForecaster


class LastValueForecaster(BaseForecaster):
    """
    Repeat the last observed time step for the full forecast horizon.
    """

    def predict(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        x: (batch, lookback, channels)
        return: (batch, horizon, channels)
        """
        if input_mask is not None:
            raise ValueError(
                "LastValueForecaster does not support native missing-aware input. "
                "Use Protocol I with an explicit imputer."
            )
        last_step = x[:, -1:, :]
        preds = np.repeat(last_step, repeats=horizon, axis=1)
        return preds


class HistoryMeanForecaster(BaseForecaster):
    """
    Predict the mean of the historical window, repeated across the forecast horizon.
    """

    def predict(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        x: (batch, lookback, channels)
        return: (batch, horizon, channels)
        """
        if input_mask is not None:
            raise ValueError(
                "HistoryMeanForecaster does not support native missing-aware input. "
                "Use Protocol I with an explicit imputer."
            )
        mean_step = np.mean(x, axis=1, keepdims=True)
        preds = np.repeat(mean_step, repeats=horizon, axis=1)
        return preds


class DriftForecaster(BaseForecaster):
    """
    Estimate linear drift using the first and last points in the lookback window,
    then extrapolate forward across the forecast horizon.
    """

    def predict(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        x: (batch, lookback, channels)
        return: (batch, horizon, channels)
        """
        if input_mask is not None:
            raise ValueError(
                "DriftForecaster does not support native missing-aware input. "
                "Use Protocol I with an explicit imputer."
            )
        lookback = x.shape[1]
        start = x[:, :1, :]
        end = x[:, -1:, :]
        denom = float(max(1, lookback - 1))
        drift = (end - start) / denom
        steps = np.arange(1, horizon + 1, dtype=float).reshape(1, horizon, 1)
        preds = end + drift * steps
        return preds
