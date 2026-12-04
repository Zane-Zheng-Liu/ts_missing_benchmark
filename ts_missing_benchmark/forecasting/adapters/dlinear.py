from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ts_missing_benchmark.baselines.dlinear.model import DLinearModel
from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


class DLinearAdapter(ForecastingAdapter):
    """Non-missing-aware adapter for DLinear (AAAI 2023)."""

    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        kernel_size: int = 25,
        individual: bool = False,
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.device = device
        self.defaults = {
            "kernel_size": int(kernel_size),
            "individual": bool(individual),
        }
        self._shape_key: tuple[int, int, int] | None = None

    def load_model(self) -> None:
        return None

    def _ensure_model_for_shape(self, seq_len: int, pred_len: int, enc_in: int) -> None:
        shape_key = (seq_len, pred_len, enc_in)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        model = DLinearModel(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            **self.defaults,
        )
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"DLinear checkpoint not found: {self.checkpoint_path}")
            state_dict = torch.load(self.checkpoint_path, map_location=self.device)
            model.load_state_dict(state_dict)

        model.to(self.device)
        model.eval()
        self._model = model
        self._shape_key = shape_key

    def preprocess(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> Any:
        if x.ndim != 3:
            raise ValueError(
                f"DLinearAdapter expects shape (batch, lookback, channels), got {x.shape}"
            )
        if input_mask is not None:
            raise ValueError(
                "DLinearAdapter does not accept input_mask. Use precomputed imputed CSVs."
            )
        if np.isnan(x).any():
            raise ValueError(
                "DLinearAdapter requires complete imputed input without NaN. "
                "Load data from preprocess_missing/{method}_imputation/ or not_missing/."
            )

        _, seq_len, enc_in = x.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, enc_in=enc_in)

        import torch

        return {"inputs": torch.as_tensor(x, dtype=torch.float32, device=self.device)}

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        with torch.no_grad():
            return self._model(model_inputs["inputs"])

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        return raw_outputs.detach().cpu().numpy().astype(np.float64, copy=False)
