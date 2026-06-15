from __future__ import annotations

import numpy as np


def create_windows(
    series_input: np.ndarray,
    series_target: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    series_input: imputed historical series, shape (T, C)
    series_target: clean original series, shape (T, C)

    Returns:
        X: (N, lookback, C)
        y: (N, horizon, C)
    """
    if len(series_input) != len(series_target):
        raise ValueError("series_input and series_target must have the same length.")

    total_len = len(series_input)
    max_start = total_len - lookback - horizon + 1

    if max_start <= 0:
        raise ValueError("Series is too short for the given lookback and horizon.")

    xs = []
    ys = []

    for start in range(max_start):
        x = series_input[start:start + lookback]
        y = series_target[start + lookback:start + lookback + horizon]
        xs.append(x)
        ys.append(y)

    return np.array(xs, dtype=float), np.array(ys, dtype=float)