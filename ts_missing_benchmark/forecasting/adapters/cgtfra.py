from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch.nn.functional as F

from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def cgtfra_alignment_loss(a_attn: Any, a_gnn: Any, loss_type: str = "kl") -> Any:
    """Official CAL from CGTFra/experiments/exp_long_term_forecasting.py."""
    import torch

    bsz, _heads, _n, _ = a_attn.shape
    a_attn_aligned = torch.mean(a_attn, dim=1)
    if a_attn_aligned.shape != a_gnn.shape:
        raise ValueError("Do not match between A_attn and A_gnn!")
    if loss_type == "mse":
        return F.mse_loss(a_attn_aligned, a_gnn)
    if loss_type == "mae":
        return F.l1_loss(a_attn_aligned, a_gnn)
    if loss_type == "cosine":
        cos_sim = F.cosine_similarity(
            a_attn_aligned.view(bsz, -1),
            a_gnn.view(bsz, -1),
            dim=-1,
        )
        return 1 - cos_sim.mean()
    if loss_type == "kl":
        p = F.log_softmax(a_attn_aligned.view(bsz, -1), dim=-1)
        q = F.softmax(a_gnn.view(bsz, -1), dim=-1)
        return F.kl_div(p, q, reduction="batchmean")
    raise ValueError(f"Unsupported CGTFra loss_type: {loss_type}")


def cgtfra_cal_loss(attns: list[Any], adj: list[Any], *, e_layers: int, loss_type: str) -> Any:
    import torch

    total = torch.tensor(0.0, device=attns[0].device)
    for layer_idx in range(int(e_layers)):
        total = total + cgtfra_alignment_loss(
            attns[layer_idx].permute(0, 1, 3, 2),
            adj[layer_idx],
            loss_type=loss_type,
        )
    return total


class CGTFraAdapter(ForecastingAdapter):
    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        repo_root: str = "external/Consistent-CGTFra/CGTFra",
        device: str = "cpu",
        d_model: int = 192,
        d_ff: int = 256,
        e_layers: int = 1,
        n_heads: int = 8,
        factor: int = 1,
        dropout: float = 0.1,
        activation: str = "gelu",
        use_norm: bool = True,
        class_strategy: str = "projection",
        nodedim: int = 10,
        hops: int = 2,
        gcn_dropout: float = 0.2,
        dropout_output: float = 0.2,
        dropout_newadd: float = 0.2,
        Lambda: float = 1.0,
        loss_type: str = "kl",
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.repo_root = _resolve_repo_path(repo_root)
        self.device = device
        self.Lambda = float(Lambda)
        self.loss_type = str(loss_type)
        self.defaults = {
            "d_model": int(d_model),
            "d_ff": int(d_ff),
            "e_layers": int(e_layers),
            "n_heads": int(n_heads),
            "factor": int(factor),
            "dropout": float(dropout),
            "activation": str(activation),
            "use_norm": bool(use_norm),
            "class_strategy": str(class_strategy),
            "nodedim": int(nodedim),
            "hops": int(hops),
            "gcn_dropout": float(gcn_dropout),
            "dropout_output": float(dropout_output),
            "dropout_newadd": float(dropout_newadd),
        }
        self._shape_key: tuple[int, int, int] | None = None

    def load_model(self) -> Any:
        return None

    def _import_model_class(self) -> Any:
        try:
            import torch_dct  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "CGTFra requires torch-dct (FrequencyMaskResample). "
                "Install torch-dct without changing core PyTorch/CUDA versions."
            ) from exc
        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f"CGTFra repo root not found: {self.repo_root}. "
                "Clone Consistent-CGTFra and point to the CGTFra/ subdirectory."
            )
        repo_abs = str(self.repo_root.resolve())
        if repo_abs in sys.path:
            sys.path.remove(repo_abs)
        sys.path.insert(0, repo_abs)
        for key in list(sys.modules):
            if (
                key in {"model", "layers", "utils"}
                or key.startswith("model.")
                or key.startswith("layers.")
                or key.startswith("utils.")
            ):
                del sys.modules[key]
        import importlib

        module = importlib.import_module("model.CGTFra")
        if not hasattr(module, "Model"):
            raise ImportError(f"CGTFra module missing Model under {self.repo_root}")
        return module.Model

    def _build_configs(self, *, seq_len: int, pred_len: int, channels: int) -> Any:
        return SimpleNamespace(
            seq_len=seq_len,
            pred_len=pred_len,
            enc_in=channels,
            dec_in=channels,
            c_out=channels,
            output_attention=False,
            use_norm=self.defaults["use_norm"],
            d_model=self.defaults["d_model"],
            d_ff=self.defaults["d_ff"],
            e_layers=self.defaults["e_layers"],
            n_heads=self.defaults["n_heads"],
            factor=self.defaults["factor"],
            dropout=self.defaults["dropout"],
            activation=self.defaults["activation"],
            embed="timeF",
            freq="h",
            class_strategy=self.defaults["class_strategy"],
            nodedim=self.defaults["nodedim"],
            hops=self.defaults["hops"],
            gcn_dropout=self.defaults["gcn_dropout"],
            dropout_output=self.defaults["dropout_output"],
            dropout_newadd=self.defaults["dropout_newadd"],
        )

    def _ensure_model_for_shape(self, *, seq_len: int, pred_len: int, channels: int) -> None:
        shape_key = (seq_len, pred_len, channels)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        Model = self._import_model_class()
        model = Model(self._build_configs(seq_len=seq_len, pred_len=pred_len, channels=channels))
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"CGTFra checkpoint not found: {self.checkpoint_path}")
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
            raise ValueError(f"CGTFraAdapter expects (batch, lookback, channels), got {x.shape}")
        if input_mask is not None:
            raise ValueError("CGTFraAdapter does not accept input_mask.")
        if np.isnan(x).any():
            raise ValueError("CGTFraAdapter requires complete input without NaN.")
        batch, seq_len, channels = x.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, channels=channels)

        import torch

        label_len = max(1, seq_len // 2)
        return {
            "x_enc": torch.as_tensor(x, dtype=torch.float32, device=self.device),
            "x_mark_enc": torch.zeros((batch, seq_len, 4), dtype=torch.float32, device=self.device),
            "x_dec": torch.zeros(
                (batch, label_len + horizon, channels), dtype=torch.float32, device=self.device
            ),
            "x_mark_dec": torch.zeros(
                (batch, label_len + horizon, 4), dtype=torch.float32, device=self.device
            ),
        }

    def forward_train(self, model_inputs: Any) -> tuple[Any, Any, Any]:
        outputs, attns, adj = self._model(
            model_inputs["x_enc"],
            model_inputs["x_mark_enc"],
            model_inputs["x_dec"],
            model_inputs["x_mark_dec"],
        )
        return outputs, attns, adj

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        with torch.no_grad():
            outputs, _attns, _adj = self._model(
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
