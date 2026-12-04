from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ts_missing_benchmark.baselines.timeperceiver.model import TimePerceiverModel
from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import (
    FIXED_IMPUTER_PROTOCOL,
    NATIVE_MISSING_AWARE_PROTOCOL,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


class TimePerceiverAdapter(ForecastingAdapter):
    """Missing-aware adapter for TimePerceiver (NeurIPS 2025)."""

    supported_protocol_types = (
        NATIVE_MISSING_AWARE_PROTOCOL,
        FIXED_IMPUTER_PROTOCOL,
    )
    supports_incomplete_input = True
    supports_input_mask = True

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        patch_len: int = 16,
        d_model: int = 128,
        d_ff: int = 256,
        n_heads: int = 4,
        num_latents: int = 16,
        latent_dim: int = 64,
        latent_d_ff: int = 128,
        num_latent_blocks: int = 1,
        dropout: float = 0.1,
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
            "num_latents": int(num_latents),
            "latent_dim": int(latent_dim),
            "latent_d_ff": int(latent_d_ff),
            "num_latent_blocks": int(num_latent_blocks),
            "dropout": float(dropout),
        }
        self._shape_key: tuple[int, int, int] | None = None

    def load_model(self) -> None:
        return None

    def _ensure_model_for_shape(self, seq_len: int, pred_len: int, enc_in: int) -> None:
        shape_key = (seq_len, pred_len, enc_in)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        model = TimePerceiverModel(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=enc_in,
            **self.defaults,
        )
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"TimePerceiver checkpoint not found: {self.checkpoint_path}"
                )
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
                f"TimePerceiverAdapter expects (batch, lookback, channels), got {x.shape}"
            )
        values = x.astype(np.float32, copy=False)
        if input_mask is None:
            observed_mask = ~np.isnan(values)
        else:
            observed_mask = input_mask.astype(bool, copy=False)
        values = np.nan_to_num(values, nan=0.0)

        _, seq_len, enc_in = values.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, enc_in=enc_in)

        import torch

        return {
            "values": torch.as_tensor(values, dtype=torch.float32, device=self.device),
            "mask": torch.as_tensor(
                observed_mask.astype(np.float32), dtype=torch.float32, device=self.device
            ),
        }

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        with torch.no_grad():
            return self._model(model_inputs["values"], model_inputs["mask"])

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        return raw_outputs.detach().cpu().numpy().astype(np.float64, copy=False)
