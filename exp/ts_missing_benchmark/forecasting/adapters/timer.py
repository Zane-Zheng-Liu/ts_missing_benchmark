from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter


class TimerAdapter(ForecastingAdapter):
    """
    Skeleton adapter for a future TSFM-Bench Timer-style model integration.

    This class intentionally does not integrate a real external dependency yet.
    It exists to define a clean boundary between the benchmark and future
    third-party model code.
    """
    is_placeholder_model = True

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.device = device

    def load_model(self) -> Any:
        # Future checkpoint loading would happen here.
        # Example responsibilities:
        # - resolve a local checkpoint path
        # - load model weights or config files
        # - validate external dependencies are installed
        #
        # Future model initialization would happen here.
        # Example responsibilities:
        # - construct the Timer model object
        # - move it to the selected device
        # - switch to eval mode
        raise NotImplementedError(
            "TimerAdapter.load_model() is a placeholder until the real TSFM-Bench model is integrated."
        )

    def preprocess(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> Any:
        # Future preprocessing would happen here.
        # Example responsibilities:
        # - validate expected input shape
        # - normalize or scale values if required by the model
        # - convert numpy arrays to tensors
        # - package auxiliary metadata expected by the model
        if x.ndim != 3:
            raise ValueError(
                f"TimerAdapter expects input with shape (batch, lookback, channels), got {x.shape}"
            )
        return {
            "inputs": x,
            "horizon": horizon,
        }

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        # Future inference would happen here.
        # Example responsibilities:
        # - call the external model forward pass
        # - disable gradients or use inference mode
        # - handle batch sizing or device transfer
        raise NotImplementedError(
            "TimerAdapter.run_inference() is a placeholder until the real TSFM-Bench model is integrated."
        )

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        # Future postprocessing would happen here.
        # Example responsibilities:
        # - convert tensors back to numpy
        # - reshape outputs to (batch, horizon, channels)
        # - reverse any scaling applied during preprocessing
        # - validate output dimensions before returning
        raise NotImplementedError(
            "TimerAdapter.postprocess() is a placeholder until the real TSFM-Bench model is integrated."
        )
