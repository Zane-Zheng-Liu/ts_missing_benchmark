from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


class SEMPOAdapter(ForecastingAdapter):
    """
    Inference adapter for SEMPO (NeurIPS 2025).

    Non-missing-aware: complete/imputed history only.
    Official code: https://github.com/mala-lab/SEMPO
    """

    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        repo_root: str = "external/SEMPO",
        device: str = "cpu",
        patch_len: int = 64,
        stride: int = 64,
        d_model: int = 128,
        n_heads: int = 2,
        e_layers: int = 1,
        d_layers: int = 1,
        d_ff: int = 128,
        dropout: float = 0.1,
        domain_len: int = 128,
        horizon_lengths: list[int] | tuple[int, ...] = (1, 96, 192, 336, 720),
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.repo_root = _resolve_repo_path(repo_root)
        self.device = device
        self.defaults = {
            "patch_len": int(patch_len),
            "stride": int(stride),
            "d_model": int(d_model),
            "n_heads": int(n_heads),
            "e_layers": int(e_layers),
            "d_layers": int(d_layers),
            "d_ff": int(d_ff),
            "dropout": float(dropout),
            "domain_len": int(domain_len),
            "horizon_lengths": [int(x) for x in horizon_lengths],
        }
        self._shape_key: tuple[int, int] | None = None

    def load_model(self) -> Any:
        return None

    def _build_args(self, *, seq_len: int, pred_len: int, channels: int) -> Any:
        return SimpleNamespace(
            model="SEMPO",
            data="CI",
            setting="benchmark_inference",
            seq_len=seq_len,
            label_len=max(1, seq_len // 2),
            pred_len=pred_len,
            c_in=channels,
            head_type="prediction",
            features="M",
            output_attention=False,
            **self.defaults,
        )

    def _ensure_model_for_shape(self, *, seq_len: int, pred_len: int, channels: int) -> None:
        shape_key = (seq_len, channels)
        if self._model is not None and self._shape_key == shape_key:
            return

        if self.checkpoint_path is not None and not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"SEMPO checkpoint not found: {self.checkpoint_path}. "
                "Train with scripts/benchmark/train_forecasters.py first."
            )
        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f"SEMPO repo root not found: {self.repo_root}. "
                "Clone https://github.com/mala-lab/SEMPO into external/SEMPO."
            )

        repo_abs = str(self.repo_root.resolve())
        if repo_abs in sys.path:
            sys.path.remove(repo_abs)
        sys.path.insert(0, repo_abs)
        # Pipeline eval already imports this repo's `layers`/`models`. Drop them
        # so official SEMPO `from layers.SEMPO_EncDec` resolves to external/SEMPO.
        for key in list(sys.modules):
            if key == "layers" or key.startswith("layers.") or key == "models" or key.startswith("models."):
                del sys.modules[key]

        try:
            import importlib.util
            import torch

            # Prefer a path-scoped import: a bare `from models import SEMPO`
            # can resolve to an unrelated top-level `models` package already on
            # sys.path (common conflict during pipeline evaluation).
            sempo_file = self.repo_root / "models" / "SEMPO.py"
            if not sempo_file.is_file():
                raise FileNotFoundError(f"SEMPO model file not found: {sempo_file}")
            spec = importlib.util.spec_from_file_location(
                "sempo_official_module",
                sempo_file,
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load SEMPO module spec from {sempo_file}")
            sempo_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sempo_module)
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "Failed to import official SEMPO. Install its requirements and check "
                f"repo_root={self.repo_root}. Underlying error: {type(exc).__name__}: {exc}"
            ) from exc

        if not hasattr(sempo_module, "Model"):
            raise ImportError(
                f"SEMPO module at {sempo_file} does not define Model; got {dir(sempo_module)}"
            )

        args = self._build_args(seq_len=seq_len, pred_len=pred_len, channels=channels)
        model = sempo_module.Model(args).float().to(self.device)

        if self.checkpoint_path is not None:
            ckpt_obj = torch.load(self.checkpoint_path, map_location=self.device)
            state_dict = ckpt_obj
            if isinstance(ckpt_obj, dict):
                if "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
                    state_dict = ckpt_obj["model"]
                elif "state_dict" in ckpt_obj and isinstance(ckpt_obj["state_dict"], dict):
                    state_dict = ckpt_obj["state_dict"]
            model.load_state_dict(state_dict, strict=False)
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
                f"SEMPOAdapter expects shape (batch, lookback, channels), got {x.shape}"
            )
        if input_mask is not None:
            raise ValueError(
                "SEMPOAdapter does not accept input_mask. "
                "Use complete/imputed CSVs from preprocess_missing/{method}_imputation or not_missing."
            )
        if np.isnan(x).any():
            raise ValueError(
                "SEMPOAdapter requires complete input without NaN (non-missing-aware)."
            )

        batch_size, seq_len, channels = x.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, channels=channels)

        import torch

        label_len = max(1, seq_len // 2)
        return {
            "x_enc": torch.as_tensor(x, dtype=torch.float32, device=self.device),
            "x_mark_enc": torch.zeros(
                (batch_size, seq_len, 1), dtype=torch.float32, device=self.device
            ),
            "x_dec": torch.zeros(
                (batch_size, label_len + horizon, channels),
                dtype=torch.float32,
                device=self.device,
            ),
            "x_mark_dec": torch.zeros(
                (batch_size, label_len + horizon, 1),
                dtype=torch.float32,
                device=self.device,
            ),
            "horizon": horizon,
        }

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        with torch.no_grad():
            outputs, _ = self._model(
                model_inputs["x_enc"],
                model_inputs["x_mark_enc"],
                model_inputs["x_dec"],
                model_inputs["x_mark_dec"],
            )
        return outputs

    @staticmethod
    def select_horizon_output(raw_outputs: Any, horizon: int) -> Any:
        tensors = [raw_outputs] if hasattr(raw_outputs, "shape") else list(raw_outputs)
        for out in tensors:
            if int(out.shape[1]) == int(horizon):
                return out
        best = max(tensors, key=lambda tensor: int(tensor.shape[1]))
        if int(best.shape[1]) < int(horizon):
            raise ValueError(
                f"SEMPO output horizon too short: got {best.shape[1]}, required {horizon}."
            )
        return best[:, -horizon:, :]

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        return (
            self.select_horizon_output(raw_outputs, horizon)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64, copy=False)
        )
