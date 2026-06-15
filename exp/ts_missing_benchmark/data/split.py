from __future__ import annotations

import numpy as np


def split_by_ratio(
    data: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split time series by time order.
    """
    total = len(data)
    if total == 0:
        raise ValueError("Empty data.")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train = data[:train_end]
    val = data[train_end:val_end]
    test = data[val_end:]

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Train or test split is empty.")

    return train, val, test