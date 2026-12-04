from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

ProtocolType = Literal[
    "fixed_imputer_forecasting",
    "native_missing_aware_forecasting",
]
FIXED_IMPUTER_PROTOCOL: ProtocolType = "fixed_imputer_forecasting"
NATIVE_MISSING_AWARE_PROTOCOL: ProtocolType = "native_missing_aware_forecasting"


@dataclass(frozen=True)
class ForecastInput:
    """
    Benchmark-standard forecasting input container.

    `values` is always shaped `(batch, lookback, channels)`.
    `observed_mask`, when provided, uses True for observed positions.
    """

    values: np.ndarray
    observed_mask: np.ndarray | None = None


class BaseForecaster:
    """
    Common capability surface for benchmark forecasters.
    """

    supported_protocol_types: tuple[ProtocolType, ...] = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input: bool = False
    supports_input_mask: bool = False
    is_placeholder_model: bool = False

    def supports_protocol(self, protocol_type: ProtocolType) -> bool:
        return protocol_type in self.supported_protocol_types


class Forecaster(Protocol):
    """Common interface for inference-only forecasting models."""

    supported_protocol_types: tuple[ProtocolType, ...]
    supports_incomplete_input: bool
    supports_input_mask: bool
    is_placeholder_model: bool

    def supports_protocol(self, protocol_type: ProtocolType) -> bool:
        ...

    def predict(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Args:
            x: shape (batch, lookback, channels)
            horizon: forecast horizon length
            input_mask: optional boolean mask with True for observed positions

        Returns:
            np.ndarray with shape (batch, horizon, channels)
        """
        ...
