from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ts_missing_benchmark.forecasting.base import BaseForecaster


class ForecastingAdapter(BaseForecaster, ABC):
    """
    Lightweight template for external forecasting model adapters.

    Adapters keep model-specific lifecycle logic isolated from the
    experiment runner:
    1. lazy model loading
    2. preprocessing
    3. inference
    4. postprocessing
    """

    def __init__(self) -> None:
        self._model: Any | None = None

    def predict(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Standard forecasting entry point used by the benchmark.

        Args:
            x: shape (batch, lookback, channels)
            horizon: forecast horizon length
            input_mask: optional boolean mask with True for observed positions

        Returns:
            np.ndarray with shape (batch, horizon, channels)
        """
        if input_mask is not None and not self.supports_input_mask:
            raise ValueError(
                f"{self.__class__.__name__} does not support input masks or "
                "native missing-aware forecasting yet."
            )
        self._ensure_model_loaded()
        model_inputs = self.preprocess(x=x, horizon=horizon, input_mask=input_mask)
        raw_outputs = self.run_inference(model_inputs=model_inputs, horizon=horizon)
        return self.postprocess(
            raw_outputs=raw_outputs,
            x=x,
            horizon=horizon,
            input_mask=input_mask,
        )

    def _ensure_model_loaded(self) -> None:
        if self._model is None:
            self._model = self.load_model()

    @abstractmethod
    def load_model(self) -> Any:
        """Load checkpoints and initialize the external model."""

    @abstractmethod
    def preprocess(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> Any:
        """Convert benchmark inputs into the external model input format."""

    @abstractmethod
    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        """Run forward inference with the external model."""

    @abstractmethod
    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Convert raw model outputs back into benchmark output format."""
