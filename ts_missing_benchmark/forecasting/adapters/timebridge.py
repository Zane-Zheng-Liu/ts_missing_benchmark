from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ts_missing_benchmark.baselines.timebridge.model import TimeBridgeModel
from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


class TimeBridgeAdapter(ForecastingAdapter):
    """
    Inference adapter for TimeBridge (ICML 2025).

    Non-missing-aware: feed complete/imputed history only.
    Official code: https://github.com/Hank0626/TimeBridge
    """

    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        patch_len: int = 16,
        d_model: int = 128,
        d_ff: int = 256,
        n_heads: int = 8,
        e_layers: int = 2,
        c_layers: int = 1,
        down_patches: int | None = None,
        dropout: float = 0.1,
        moving_avg: int = 25,
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.device = device
        self.defaults = {
            "patch_len": int(patch_len),
            "d_model": int(d_model),
            "d_ff": int(d_ff),
            "n_heads": int(n_heads),
            "e_layers": int(e_layers),
            "c_layers": int(c_layers),
            "down_patches": down_patches,
            "dropout": float(dropout),
            "moving_avg": int(moving_avg),
        }
        self._shape_key: tuple[int, int, int] | None = None

    def load_model(self) -> None:
        return None

    def _ensure_model_for_shape(self, seq_len: int, pred_len: int, enc_in: int) -> None:
        shape_key = (seq_len, pred_len, enc_in)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        model = TimeBridgeModel(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            **self.defaults,
        )
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"TimeBridge checkpoint not found: {self.checkpoint_path}")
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
                f"TimeBridgeAdapter expects shape (batch, lookback, channels), got {x.shape}"
            )
        if input_mask is not None:
            raise ValueError(
                "TimeBridgeAdapter does not accept input_mask. Use precomputed imputed CSVs."
            )
        if np.isnan(x).any():
            raise ValueError(
                "TimeBridgeAdapter requires complete imputed input without NaN. "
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
