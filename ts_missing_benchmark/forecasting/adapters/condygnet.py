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


def train_partition_base_b(train_values: np.ndarray) -> Any:
    """Train-only cosine residual matrix for ConDyGNet E0 init (no ETT fixed slices)."""
    import torch

    values = np.asarray(train_values, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"train_values must be (T, C), got {values.shape}")
    t_len, channels = values.shape
    ma_window = int(max(4, min(512, t_len // 100)))
    if ma_window <= 1 or ma_window >= t_len:
        residual = values - values.mean(axis=0, keepdims=True)
    else:
        import pandas as pd

        trend = (
            pd.DataFrame(values)
            .rolling(window=ma_window, center=True, min_periods=1)
            .mean()
            .to_numpy(dtype=np.float32)
        )
        residual = values - trend
    x = torch.tensor(residual, dtype=torch.float32).transpose(0, 1)
    x = x - x.mean(dim=1, keepdim=True)
    x = x / (x.norm(dim=1, keepdim=True) + 1e-8)
    cos = x @ x.transpose(0, 1)
    return torch.clamp(cos, min=0.0, max=1.0)


class ConDyGNetAdapter(ForecastingAdapter):
    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        repo_root: str = "external/ConDyGNet",
        device: str = "cpu",
        d_model: int = 128,
        d_ff: int = 128,
        e_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.3,
        patch_len: int = 4,
        R: int = 3,
        top_k: float = 0.3,
        mp_layers: int = 2,
        mp_beta: float = 0.2,
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.repo_root = _resolve_repo_path(repo_root)
        self.device = device
        self.defaults = {
            "d_model": int(d_model),
            "d_ff": int(d_ff),
            "e_layers": int(e_layers),
            "n_heads": int(n_heads),
            "dropout": float(dropout),
            "patch_len": int(patch_len),
            "R": int(R),
            "top_k": float(top_k),
            "mp_layers": int(mp_layers),
            "mp_beta": float(mp_beta),
        }
        self._shape_key: tuple[int, int, int] | None = None
        self._train_base_b: Any | None = None

    def configure_series(self, *, train_values: np.ndarray | None = None, **_: Any) -> None:
        if train_values is None:
            self._train_base_b = None
            return
        self._train_base_b = train_partition_base_b(train_values)

    def load_model(self) -> Any:
        return None

    def _import_model_module(self) -> Any:
        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f"ConDyGNet repo root not found: {self.repo_root}. "
                "Clone https://github.com/constli67/ConDyGNet into external/ConDyGNet."
            )
        repo_abs = str(self.repo_root.resolve())
        if repo_abs in sys.path:
            sys.path.remove(repo_abs)
        sys.path.insert(0, repo_abs)
        for key in list(sys.modules):
            if (
                key in {"models", "layers"}
                or key.startswith("models.")
                or key.startswith("layers.")
            ):
                del sys.modules[key]
        import importlib

        return importlib.import_module("models.ConDyGNet")

    def _build_configs(self, *, seq_len: int, pred_len: int, channels: int) -> Any:
        patch_len = self.defaults["patch_len"]
        if seq_len % patch_len != 0:
            raise ValueError(
                f"ConDyGNet requires seq_len % patch_len == 0, got {seq_len} % {patch_len}"
            )
        return SimpleNamespace(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=channels,
            c_out=channels,
            d_model=self.defaults["d_model"],
            d_ff=self.defaults["d_ff"],
            e_layers=self.defaults["e_layers"],
            n_heads=self.defaults["n_heads"],
            dropout=self.defaults["dropout"],
            patch_len=patch_len,
            R=self.defaults["R"],
            top_k=self.defaults["top_k"],
            mp_layers=self.defaults["mp_layers"],
            mp_beta=self.defaults["mp_beta"],
            pos=True,
            root_path=".",
            data_path="unused.csv",
            data="benchmark",
        )

    def _ensure_pos_embed_capacity(self, module: Any, *, max_tokens: int) -> None:
        """Official PatchEmbed hardcodes PositionalEmbedding(..., 10000).

        For electricity lookback=336: tokens = C*(T/patch_len) = 321*84 = 26964 > 10000,
        which raises size mismatch. Expand PE capacity before Model() construction.
        """
        from layers.Embed import PositionalEmbedding

        needed = int(max(10000, max_tokens + 8))
        patch_embed_cls = module.PatchEmbed
        if getattr(patch_embed_cls, "_benchmark_max_tokens", None) == needed:
            return

        _orig_init = patch_embed_cls.__init__

        def _init(self, dim, patch_len, stride=None, pos=True):  # noqa: ANN001
            import torch.nn as nn

            nn.Module.__init__(self)
            self.patch_len = int(patch_len)
            self.stride = int(self.patch_len if stride is None else stride)
            self.patch_proj = nn.Linear(self.patch_len, dim)
            self.pos = bool(pos)
            if self.pos:
                self.pe = PositionalEmbedding(dim, needed)

        patch_embed_cls.__init__ = _init  # type: ignore[method-assign]
        patch_embed_cls._benchmark_max_tokens = needed  # type: ignore[attr-defined]

    def _ensure_model_for_shape(self, *, seq_len: int, pred_len: int, channels: int) -> None:
        shape_key = (seq_len, pred_len, channels)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        module = self._import_model_module()
        configs = self._build_configs(seq_len=seq_len, pred_len=pred_len, channels=channels)
        patch_len = int(self.defaults["patch_len"])
        # ConDyGNet flattens to C*T then patches → token count = C * (T / patch_len).
        max_tokens = channels * (seq_len // patch_len)
        self._ensure_pos_embed_capacity(module, max_tokens=max_tokens)

        base_b = self._train_base_b
        if base_b is None:
            base_b = torch.eye(channels, dtype=torch.float32)
        elif int(base_b.shape[0]) != channels:
            raise ValueError(
                f"ConDyGNet train base_B channels {base_b.shape[0]} != model channels {channels}"
            )

        original = module.overall_Matrix_from_train_csv
        module.overall_Matrix_from_train_csv = lambda *args, **kwargs: base_b
        try:
            model = module.Model(configs).float()
        finally:
            module.overall_Matrix_from_train_csv = original

        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"ConDyGNet checkpoint not found: {self.checkpoint_path}")
            state = torch.load(self.checkpoint_path, map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state)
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
                f"ConDyGNetAdapter expects (batch, lookback, channels), got {x.shape}"
            )
        if input_mask is not None:
            raise ValueError("ConDyGNetAdapter does not accept input_mask.")
        if np.isnan(x).any():
            raise ValueError("ConDyGNetAdapter requires complete input without NaN.")
        batch, seq_len, channels = x.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, channels=channels)

        import torch

        label_len = max(1, seq_len // 2)
        return {
            "x_enc": torch.as_tensor(x, dtype=torch.float32, device=self.device),
            "x_mark_enc": torch.zeros((batch, seq_len, 1), dtype=torch.float32, device=self.device),
            "x_dec": torch.zeros(
                (batch, label_len + horizon, channels), dtype=torch.float32, device=self.device
            ),
            "x_mark_dec": torch.zeros(
                (batch, label_len + horizon, 1), dtype=torch.float32, device=self.device
            ),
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

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        return raw_outputs.detach().cpu().numpy().astype(np.float64, copy=False)
