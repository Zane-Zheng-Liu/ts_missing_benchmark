from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import (
    FIXED_IMPUTER_PROTOCOL,
    NATIVE_MISSING_AWARE_PROTOCOL,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _build_distance_features(observed_mask: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build max/min distance and value features for S4M forward signature.

    Returns:
        max_idx, min_idx, max_value, min_value all with shape (B, L, C)
    """
    bsz, seq_len, channels = observed_mask.shape
    prev_dist = np.zeros_like(values, dtype=np.float32)
    next_dist = np.zeros_like(values, dtype=np.float32)
    prev_val = np.zeros_like(values, dtype=np.float32)
    next_val = np.zeros_like(values, dtype=np.float32)

    for b in range(bsz):
        for c in range(channels):
            # previous observed
            last_obs_idx = -1
            last_obs_val = 0.0
            for t in range(seq_len):
                if observed_mask[b, t, c]:
                    last_obs_idx = t
                    last_obs_val = float(values[b, t, c])
                prev_dist[b, t, c] = float(t - last_obs_idx) if last_obs_idx >= 0 else float(seq_len)
                prev_val[b, t, c] = last_obs_val

            # next observed
            next_obs_idx = -1
            next_obs_val = 0.0
            for t in range(seq_len - 1, -1, -1):
                if observed_mask[b, t, c]:
                    next_obs_idx = t
                    next_obs_val = float(values[b, t, c])
                next_dist[b, t, c] = float(next_obs_idx - t) if next_obs_idx >= 0 else float(seq_len)
                next_val[b, t, c] = next_obs_val

    return next_dist, prev_dist, next_val, prev_val


def _stabilize_constant_features(feat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Avoid official S4M ``(x-mean)/std`` exploding when a feature is constant.

    Fully-observed EXP-2 windows make distance-to-observation all zeros, so
    ``std==0`` and the decay-imputation path becomes NaN. Row-missing windows
    can make max/min *value* features constant (all zeros) for the same reason.
    A time ramp keeps std>0 without changing the model's forward signature.
    """
    out = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=True)
    std = out.std(axis=1, keepdims=True)
    if not np.any(std < eps):
        return out
    ramp = np.arange(out.shape[1], dtype=np.float32).reshape(1, -1, 1)
    return np.where(std < eps, ramp, out)


class S4MAdapter(ForecastingAdapter):
    """Missing-aware S4M adapter using official WINTERWEEL/S4M implementation.

    This adapter loads model code from external repo path and requires a trained
    checkpoint. It supports both NaN-only and value+mask input patterns.
    """

    supported_protocol_types = (
        FIXED_IMPUTER_PROTOCOL,
        NATIVE_MISSING_AWARE_PROTOCOL,
    )
    supports_incomplete_input = True
    supports_input_mask = True

    def __init__(
        self,
        *,
        checkpoint_path: str,
        repo_root: str = "external/S4M/s4m",
        device: str = "cuda:0",
        d_model: int = 256,
        d_ff: int = 256,
        e_layers: int = 8,
        dropout: float = 0.1,
        n_heads: int = 8,
        en_conv_hidden_size: int = 256,
        short_len: int = 32,
        K: int = 10,
        M: int = 50,
        topK: int = 20,
        topM: int = 100,
        memory_size: int = 200,
        per_mem_size: int = 5,
        momentum: float = 0.99,
        thres1: float = 0.95,
        thres2: float = 0.6,
        fillna: str = "mean",
    ) -> None:
        super().__init__()
        self.checkpoint_path = _resolve_repo_path(checkpoint_path)
        self.repo_root = _resolve_repo_path(repo_root)
        # Official S4M Bank.forward hardcodes memory tensors onto CUDA via `.cuda()`.
        # Keep the adapter model on CUDA whenever available to avoid CPU/CUDA mismatch.
        try:
            import torch

            if str(device).startswith("cpu") and torch.cuda.is_available():
                self.device = "cuda:0"
            else:
                self.device = device
        except Exception:
            self.device = device
        self.defaults = {
            "d_model": d_model,
            "d_ff": d_ff,
            "e_layers": e_layers,
            "dropout": dropout,
            "n_heads": n_heads,
            "en_conv_hidden_size": en_conv_hidden_size,
            "short_len": short_len,
            "K": K,
            "M": M,
            "topK": topK,
            "topM": topM,
            "memory_size": memory_size,
            "per_mem_size": per_mem_size,
            "momentum": momentum,
            "thres1": thres1,
            "thres2": thres2,
            "fillna": fillna,
        }
        self._shape_key: tuple[int, int] | None = None

    def _build_args(self, seq_len: int, pred_len: int, channels: int) -> Any:
        return SimpleNamespace(
            model="S4M",
            mask=True,
            classification=0,
            plot=0,
            is_training=0,
            d_var=channels,
            seq_len=seq_len,
            pred_len=pred_len,
            label_len=max(1, seq_len // 2),
            enc_in=channels,
            dec_in=channels,
            c_out=channels,
            factor=1,
            output_attention=False,
            input_keep_prob=0.9,
            output_keep_prob=0.9,
            en_rnn_hidden_sizes=[20, 32],
            n=10,
            W=6,
            **self.defaults,
        )

    def load_model(self) -> Any:
        # Delayed to shape-aware path in preprocess.
        return None

    def _ensure_model_for_shape(self, seq_len: int, pred_len: int, channels: int) -> None:
        shape_key = (seq_len, channels)
        if self._model is not None and self._shape_key == shape_key:
            return

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"S4M checkpoint not found: {self.checkpoint_path}. "
                "Please train S4M first and provide --checkpoint_path."
            )
        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f"S4M repo root not found: {self.repo_root}. "
                "Expected official repo at WINTERWEEL/S4M."
            )

        repo_abs = str(self.repo_root.resolve())
        # Official S4M.py does `from S4.s4.models.s4.s4 import S4Block`.
        # Training (train_s4m.py) puts both s4m/ and s4m/model/ on PYTHONPATH;
        # evaluation must do the same or import fails with "No module named 'S4'".
        model_abs = str((self.repo_root / "model").resolve())
        for path in (model_abs, repo_abs):
            if path not in sys.path:
                sys.path.insert(0, path)

        try:
            import torch
            from model import S4M as external_s4m
        except Exception as exc:  # pragma: no cover - depends on optional third-party env
            raise ImportError(
                "Failed to import official S4M code. Please install dependencies from "
                "WINTERWEEL/S4M (environment.yaml) and ensure repo_root points to s4m/."
            ) from exc

        args = self._build_args(seq_len=seq_len, pred_len=pred_len, channels=channels)
        model = external_s4m.Model(args).float().to(self.device)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
            # Official S4M checkpoint also stores memory-bank tensors outside state_dict.
            if "memory" in ckpt and ckpt["memory"] is not None:
                mem = ckpt["memory"]
                if isinstance(mem, list):
                    model.mem_net.memory.memory = [t.to(self.device) if hasattr(t, "to") else t for t in mem]
                else:
                    model.mem_net.memory.memory = mem.to(self.device) if hasattr(mem, "to") else mem
            if "repre" in ckpt and ckpt["repre"] is not None:
                repre = ckpt["repre"]
                model.mem_net.memory.repre = repre.to(self.device) if hasattr(repre, "to") else repre
            if "num_dic" in ckpt:
                model.mem_net.memory.num_dic = ckpt["num_dic"]
        else:
            model.load_state_dict(ckpt, strict=False)
        model.mem_net.is_training = 0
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
            raise ValueError(f"S4MAdapter expects (batch, lookback, channels), got {x.shape}")
        values = x.astype(np.float32, copy=False)
        if input_mask is None:
            observed_mask = ~np.isnan(values)
        else:
            observed_mask = input_mask.astype(bool, copy=False)
        values = np.nan_to_num(values, nan=0.0)
        max_idx, min_idx, max_value, min_value = _build_distance_features(observed_mask, values)
        max_idx = _stabilize_constant_features(max_idx)
        min_idx = _stabilize_constant_features(min_idx)
        max_value = _stabilize_constant_features(max_value)
        min_value = _stabilize_constant_features(min_value)
        bsz, seq_len, channels = values.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, channels=channels)

        import torch

        return {
            "seq_x": torch.as_tensor(values, dtype=torch.float32, device=self.device),
            "seq_x_mask": torch.as_tensor(observed_mask.astype(np.float32), dtype=torch.float32, device=self.device),
            "max_idx": torch.as_tensor(max_idx, dtype=torch.float32, device=self.device),
            "min_idx": torch.as_tensor(min_idx, dtype=torch.float32, device=self.device),
            "max_value": torch.as_tensor(max_value, dtype=torch.float32, device=self.device),
            "min_value": torch.as_tensor(min_value, dtype=torch.float32, device=self.device),
            "batch_size": bsz,
            "horizon": horizon,
        }

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        with torch.no_grad():
            return self._model(
                model_inputs["seq_x"],
                model_inputs["seq_x_mask"],
                model_inputs["max_idx"],
                model_inputs["min_idx"],
                model_inputs["max_value"],
                model_inputs["min_value"],
            )

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        y = raw_outputs.detach().cpu().numpy()
        pred = y[:, -horizon:, :].astype(np.float64, copy=True)
        if not np.isfinite(pred).all():
            # Row-missing / sparse windows can still trip official S4M numerics
            # even after feature stabilization. Replace non-finite entries so
            # rolling evaluation can finish; those windows will score poorly.
            bad = int((~np.isfinite(pred)).sum())
            print(
                f"WARNING: S4M non-finite predictions ({bad} entries); "
                "replacing with 0.0 for this window.",
                flush=True,
            )
            pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
        return pred
