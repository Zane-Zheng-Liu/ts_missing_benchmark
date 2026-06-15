from __future__ import annotations

from typing import Any

import numpy as np

from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter


class ChronosBoltAdapter(ForecastingAdapter):
    """
    Inference-only adapter for Chronos-Bolt style zero-shot forecasting.

    This keeps external model loading and prediction logic isolated from the
    experiment runner. The adapter treats each channel independently by
    flattening (batch, lookback, channels) into a batch of univariate series,
    then reshapes the point forecasts back to the benchmark format.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str = "amazon/chronos-bolt-tiny",
        device_map: str = "cpu",
        torch_dtype: str = "float32",
        quantile_levels: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.pretrained_model_name_or_path = pretrained_model_name_or_path
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.quantile_levels = quantile_levels or [0.1, 0.5, 0.9]

    def load_model(self) -> Any:
        try:
            from chronos import BaseChronosPipeline
            import torch
        except ImportError as exc:
            raise ImportError(
                "Chronos-Bolt integration requires the optional 'chronos-forecasting' "
                "dependency and PyTorch. Install them before using model 'chronos_bolt'."
            ) from exc

        dtype = self._resolve_torch_dtype(torch)
        return BaseChronosPipeline.from_pretrained(
            self.pretrained_model_name_or_path,
            device_map=self.device_map,
            torch_dtype=dtype,
        )

    def preprocess(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> Any:
        if x.ndim != 3:
            raise ValueError(
                "ChronosBoltAdapter expects input with shape "
                f"(batch, lookback, channels), got {x.shape}"
            )

        batch_size, lookback, channels = x.shape
        flattened_inputs = np.transpose(x, (0, 2, 1)).reshape(batch_size * channels, lookback)

        return {
            "inputs": flattened_inputs.astype(np.float32, copy=False),
            "batch_size": batch_size,
            "channels": channels,
            "horizon": horizon,
        }

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        context = torch.tensor(model_inputs["inputs"], dtype=torch.float32)
        _, point_forecast = self._model.predict_quantiles(
            context,
            prediction_length=horizon,
            quantile_levels=self.quantile_levels,
            limit_prediction_length=False,
        )
        return point_forecast

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        batch_size, _, channels = x.shape
        forecast_np = raw_outputs.detach().cpu().numpy()
        forecast_np = forecast_np.reshape(batch_size, channels, horizon)
        return np.transpose(forecast_np, (0, 2, 1))

    def _resolve_torch_dtype(self, torch: Any) -> Any:
        dtype_map = {
            "float32": torch.float32,
            "float": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }
        key = str(self.torch_dtype).strip().lower()
        if key not in dtype_map:
            supported = ", ".join(sorted(dtype_map))
            raise ValueError(
                f"Unsupported torch_dtype: {self.torch_dtype}. Supported values: {supported}"
            )
        return dtype_map[key]
