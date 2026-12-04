from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ts_missing_benchmark.baselines.timemixer.model import TimeMixerModel
from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


class TimeMixerAdapter(ForecastingAdapter):
    """Non-missing-aware adapter for TimeMixer (ICLR 2024)."""

    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        d_model: int = 32,
        d_ff: int = 64,
        e_layers: int = 2,
        dropout: float = 0.1,
        moving_avg: int = 25,
        down_sampling_layers: int = 2,
        down_sampling_window: int = 2,
        use_norm: bool = True,
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.device = device
        self.defaults = {
            "d_model": int(d_model),
            "d_ff": int(d_ff),
            "e_layers": int(e_layers),
            "dropout": float(dropout),
            "moving_avg": int(moving_avg),
            "down_sampling_layers": int(down_sampling_layers),
            "down_sampling_window": int(down_sampling_window),
            "use_norm": bool(use_norm),
        }
        self._shape_key: tuple[int, int, int] | None = None

    def load_model(self) -> None:
        return None

    def _ensure_model_for_shape(self, seq_len: int, pred_len: int, enc_in: int) -> None:
        shape_key = (seq_len, pred_len, enc_in)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        model = TimeMixerModel(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            **self.defaults,
        )
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"TimeMixer checkpoint not found: {self.checkpoint_path}")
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
                f"TimeMixerAdapter expects shape (batch, lookback, channels), got {x.shape}"
            )
        if input_mask is not None:
            raise ValueError(
                "TimeMixerAdapter does not accept input_mask. Use precomputed imputed CSVs."
            )
        if np.isnan(x).any():
            raise ValueError(
                "TimeMixerAdapter requires complete imputed input without NaN. "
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
