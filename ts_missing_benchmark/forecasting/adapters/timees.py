from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from ts_missing_benchmark.forecasting.adapters.base import ForecastingAdapter
from ts_missing_benchmark.forecasting.base import FIXED_IMPUTER_PROTOCOL

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _calendar_marks(timestamps: np.ndarray) -> np.ndarray:
    import pandas as pd

    idx = pd.DatetimeIndex(pd.to_datetime(timestamps))
    return np.stack(
        [
            idx.month.to_numpy(),
            idx.day.to_numpy(),
            idx.dayofweek.to_numpy(),
            idx.hour.to_numpy(),
        ],
        axis=-1,
    ).astype(np.float32)


def _default_calendar(length: int, start: str = "2000-01-01", freq: str = "h") -> np.ndarray:
    import pandas as pd

    return _calendar_marks(pd.date_range(start=start, periods=length, freq=freq))


class TimeESAdapter(ForecastingAdapter):
    supported_protocol_types = (FIXED_IMPUTER_PROTOCOL,)
    supports_incomplete_input = False
    supports_input_mask = False

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        repo_root: str = "external/TimeES",
        device: str = "cpu",
        hidden_dim: int = 512,
        M: int = 96,
        energy_ratio: float = 0.9,
        t_emb: bool = True,
        tc_emb: bool = False,
        use_norm: bool = True,
        fast_build: bool = True,
        backbone: str = "linear",
    ) -> None:
        super().__init__()
        self.checkpoint_path = (
            _resolve_repo_path(checkpoint_path) if checkpoint_path is not None else None
        )
        self.repo_root = _resolve_repo_path(repo_root)
        self.device = device
        self.defaults = {
            "hidden_dim": int(hidden_dim),
            "M": int(M),
            "energy_ratio": float(energy_ratio),
            "t_emb": bool(t_emb),
            "tc_emb": bool(tc_emb),
            "use_norm": bool(use_norm),
            "fast_build": bool(fast_build),
            "backbone": str(backbone),
        }
        self._shape_key: tuple[int, int, int] | None = None
        self._timestamps: np.ndarray | None = None
        self._train_values: np.ndarray | None = None
        self._spectrum_meta: dict[str, Any] | None = None

    def configure_series(
        self,
        *,
        timestamps: np.ndarray | None = None,
        train_values: np.ndarray | None = None,
        **_: Any,
    ) -> None:
        self._timestamps = None if timestamps is None else np.asarray(timestamps)
        self._train_values = None if train_values is None else np.asarray(train_values, dtype=np.float32)

    def load_model(self) -> Any:
        return None

    def _ensure_src_on_path(self) -> None:
        if not self.repo_root.is_dir():
            raise FileNotFoundError(
                f"TimeES repo root not found: {self.repo_root}. "
                "Clone https://github.com/wwy155/TimeES into external/TimeES."
            )
        repo_abs = str(self.repo_root.resolve())
        if repo_abs in sys.path:
            sys.path.remove(repo_abs)
        sys.path.insert(0, repo_abs)
        for key in list(sys.modules):
            if key == "src" or key.startswith("src."):
                del sys.modules[key]

    def _compute_spectrum_meta(self, *, channels: int) -> dict[str, Any]:
        import torch
        from src.utils.evolutionary_spectra import select_frequencies_by_energy_ratio_batch
        from src.utils.pesudo_amplitude import get_initial_amplitude_right_onesided_mv

        if self._train_values is None:
            raise ValueError(
                "TimeESAdapter requires configure_series(train_values=...) before building "
                "a model without checkpoint spectrum metadata."
            )
        train = np.nan_to_num(self._train_values, nan=0.0).astype(np.float32)
        if train.ndim != 2 or train.shape[1] != channels:
            raise ValueError(
                f"TimeES train_values shape {train.shape} incompatible with channels={channels}"
            )
        train_t = torch.tensor(train.T)  # (C, T)
        a_train, _ = get_initial_amplitude_right_onesided_mv(train_t, n_fft=self.defaults["M"])
        energy = torch.mean(torch.abs(a_train) ** 2, dim=1)
        if self.defaults["energy_ratio"] >= 1.0:
            selected = [torch.arange(0, self.defaults["M"] // 2 + 1)]
        else:
            selected = select_frequencies_by_energy_ratio_batch(
                energy, self.defaults["energy_ratio"]
            )
        _, omegas = get_initial_amplitude_right_onesided_mv(
            train_t,
            n_fft=self.defaults["M"],
            return_full_omegas=True,
        )
        return {
            "selected_freqs": [idx.detach().cpu().tolist() for idx in selected],
            "omegas": omegas.detach().cpu().tolist(),
            "M": int(self.defaults["M"]),
        }

    def _build_model(
        self,
        *,
        seq_len: int,
        pred_len: int,
        channels: int,
        spectrum_meta: dict[str, Any],
    ) -> Any:
        import torch
        from src.models.TimeES import TimeES

        selected = [
            torch.as_tensor(idx, dtype=torch.long, device=self.device)
            for idx in spectrum_meta["selected_freqs"]
        ]
        omegas = torch.as_tensor(spectrum_meta["omegas"], dtype=torch.float32, device=self.device)
        return TimeES(
            seq_len,
            channels,
            pred_len,
            self.device,
            omegas=omegas,
            M=int(spectrum_meta["M"]),
            selected_freqs=selected,
            hidden_dim=self.defaults["hidden_dim"],
            t_emb=self.defaults["t_emb"],
            tc_emb=self.defaults["tc_emb"],
            use_norm=self.defaults["use_norm"],
            fast_build=self.defaults["fast_build"],
            backbone=self.defaults["backbone"],
            task="forecast",
        )

    def _ensure_model_for_shape(self, *, seq_len: int, pred_len: int, channels: int) -> None:
        shape_key = (seq_len, pred_len, channels)
        if self._model is not None and self._shape_key == shape_key:
            return

        import torch

        self._ensure_src_on_path()
        spectrum_meta = None
        state = None
        if self.checkpoint_path is not None:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError(f"TimeES checkpoint not found: {self.checkpoint_path}")
            try:
                payload = torch.load(
                    self.checkpoint_path, map_location=self.device, weights_only=False
                )
            except TypeError:
                payload = torch.load(self.checkpoint_path, map_location=self.device)
            if isinstance(payload, dict) and "state_dict" in payload:
                state = payload["state_dict"]
                spectrum_meta = payload.get("timees_meta")
            else:
                state = payload
        if spectrum_meta is None:
            spectrum_meta = self._spectrum_meta or self._compute_spectrum_meta(channels=channels)
        self._spectrum_meta = spectrum_meta
        model = self._build_model(
            seq_len=seq_len, pred_len=pred_len, channels=channels, spectrum_meta=spectrum_meta
        )
        if state is not None:
            model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self._model = model
        self._shape_key = shape_key

    def checkpoint_payload(self) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError("TimeES model is not built.")
        if self._spectrum_meta is None:
            raise RuntimeError("TimeES spectrum metadata missing.")
        return {
            "state_dict": {
                key: value.detach().cpu().clone() for key, value in self._model.state_dict().items()
            },
            "timees_meta": self._spectrum_meta,
        }

    def _window_marks_and_index(
        self,
        *,
        batch: int,
        lookback: int,
        horizon: int,
        origins: np.ndarray | None,
    ) -> dict[str, Any]:
        import torch

        if self._timestamps is not None and origins is not None:
            cal = _calendar_marks(self._timestamps)
            x_marks = []
            y_marks = []
            x_idx = []
            y_idx = []
            for origin in origins:
                origin = int(origin)
                x_marks.append(cal[origin - lookback : origin])
                y_marks.append(cal[origin : origin + horizon])
                x_idx.append(np.arange(origin - lookback, origin))
                y_idx.append(np.arange(origin, origin + horizon))
            return {
                "x_mark": torch.as_tensor(np.stack(x_marks), dtype=torch.float32, device=self.device),
                "y_mark": torch.as_tensor(np.stack(y_marks), dtype=torch.float32, device=self.device),
                "x_index": torch.as_tensor(np.stack(x_idx), dtype=torch.long, device=self.device).unsqueeze(-1),
                "y_index": torch.as_tensor(np.stack(y_idx), dtype=torch.long, device=self.device).unsqueeze(-1),
            }

        total = lookback + horizon
        cal = _default_calendar(total)
        x_mark = torch.as_tensor(cal[:lookback], dtype=torch.float32, device=self.device)
        y_mark = torch.as_tensor(cal[lookback:], dtype=torch.float32, device=self.device)
        x_index = torch.arange(lookback, device=self.device, dtype=torch.long).view(1, lookback, 1)
        y_index = torch.arange(
            lookback, lookback + horizon, device=self.device, dtype=torch.long
        ).view(1, horizon, 1)
        return {
            "x_mark": x_mark.unsqueeze(0).expand(batch, -1, -1).contiguous(),
            "y_mark": y_mark.unsqueeze(0).expand(batch, -1, -1).contiguous(),
            "x_index": x_index.expand(batch, -1, -1).contiguous(),
            "y_index": y_index.expand(batch, -1, -1).contiguous(),
        }

    def preprocess(
        self,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
        origins: np.ndarray | None = None,
    ) -> Any:
        if x.ndim != 3:
            raise ValueError(f"TimeESAdapter expects (batch, lookback, channels), got {x.shape}")
        if input_mask is not None:
            raise ValueError("TimeESAdapter does not accept input_mask.")
        if np.isnan(x).any():
            raise ValueError("TimeESAdapter requires complete input without NaN.")
        batch, seq_len, channels = x.shape
        self._ensure_model_for_shape(seq_len=seq_len, pred_len=horizon, channels=channels)

        import torch

        marks = self._window_marks_and_index(
            batch=batch, lookback=seq_len, horizon=horizon, origins=origins
        )
        return {
            "x": torch.as_tensor(x, dtype=torch.float32, device=self.device),
            **marks,
        }

    def run_inference(self, model_inputs: Any, horizon: int) -> Any:
        import torch

        with torch.no_grad():
            results, _a = self._model(
                model_inputs["x"],
                model_inputs["x_index"],
                model_inputs["y_index"],
                model_inputs["x_mark"],
                model_inputs["y_mark"],
            )
        # Official TimeESForecast permutes (B,C,T) -> (B,T,C) then takes last pred_len.
        results = results.permute(0, 2, 1)
        return results[:, -horizon:, :]

    def postprocess(
        self,
        raw_outputs: Any,
        x: np.ndarray,
        horizon: int,
        input_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        return raw_outputs.detach().cpu().numpy().astype(np.float64, copy=False)
