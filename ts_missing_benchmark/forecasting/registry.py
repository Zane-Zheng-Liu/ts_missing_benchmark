from __future__ import annotations

import os
from pathlib import Path

import yaml

from ts_missing_benchmark.forecasting.adapters import (
    ASTGIAdapter,
    CGTFraAdapter,
    ChannelTokenFormerAdapter,
    ConDyGNetAdapter,
    DLinearAdapter,
    iTransformerAdapter,
    MixLinearAdapter,
    MOSESAdapter,
    ODERNNAdapter,
    PatchTSTAdapter,
    PHATAdapter,
    SEMPOAdapter,
    S4MAdapter,
    SOFTSAdapter,
    SRSNetAdapter,
    TimeBridgeAdapter,
    TimeESAdapter,
    TimeMixerAdapter,
    TimePerceiverAdapter,
    TimesNetAdapter,
    VPNetAdapter,
)
from ts_missing_benchmark.forecasting.base import Forecaster, ProtocolType
from ts_missing_benchmark.forecasting.naive import (
    DriftForecaster,
    HistoryMeanForecaster,
    LastValueForecaster,
)


_FORECASTER_REGISTRY: dict[str, type[Forecaster]] = {
    "last_value": LastValueForecaster,
    "history_mean": HistoryMeanForecaster,
    "drift": DriftForecaster,
    "astg": ASTGIAdapter,
    "cgtfra": CGTFraAdapter,
    "channel_tokenformer": ChannelTokenFormerAdapter,
    "condygnet": ConDyGNetAdapter,
    "dlinear": DLinearAdapter,
    "itransformer": iTransformerAdapter,
    "mixlinear": MixLinearAdapter,
    "moses": MOSESAdapter,
    "ode_rnn": ODERNNAdapter,
    "patchtst": PatchTSTAdapter,
    "phat": PHATAdapter,
    "sempo": SEMPOAdapter,
    "s4m": S4MAdapter,
    "softs": SOFTSAdapter,
    "srsnet": SRSNetAdapter,
    "timebridge": TimeBridgeAdapter,
    "timees": TimeESAdapter,
    "timemixer": TimeMixerAdapter,
    "timeperceiver": TimePerceiverAdapter,
    "timesnet": TimesNetAdapter,
    "vpnet": VPNetAdapter,
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ADAPTER = _REPO_ROOT / "config" / "model_adapters.yaml"
DEFAULT_MODEL_ADAPTER_CONFIG_PATH = Path(
    os.environ.get("TS_MISSING_BENCHMARK_MODEL_CONFIG", str(_DEFAULT_ADAPTER))
)


def _load_model_adapter_config() -> dict[str, dict]:
    if not DEFAULT_MODEL_ADAPTER_CONFIG_PATH.exists():
        return {}

    with open(DEFAULT_MODEL_ADAPTER_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if not isinstance(config, dict):
        raise ValueError(
            "Model adapter config must be a mapping in "
            f"{DEFAULT_MODEL_ADAPTER_CONFIG_PATH}"
        )

    model_configs = config.get("forecasting_models", config)
    if not isinstance(model_configs, dict):
        raise ValueError(
            "forecasting_models must be a mapping in "
            f"{DEFAULT_MODEL_ADAPTER_CONFIG_PATH}"
        )

    normalized_config = {}
    for model_name, model_kwargs in model_configs.items():
        key = str(model_name).strip().lower()
        if model_kwargs is None:
            normalized_config[key] = {}
        elif isinstance(model_kwargs, dict):
            normalized_config[key] = model_kwargs
        else:
            raise ValueError(
                f"Model adapter config for {model_name!r} must be a mapping or null."
            )
    return normalized_config


def register_forecaster(name: str, cls: type[Forecaster]) -> None:
    """Register or override a forecaster by config key (case-insensitive)."""
    key = str(name).strip().lower()
    _FORECASTER_REGISTRY[key] = cls


def get_forecaster(model_name: str, **overrides: object) -> Forecaster:
    model_key = str(model_name).strip().lower()
    if model_key not in _FORECASTER_REGISTRY:
        supported = ", ".join(sorted(_FORECASTER_REGISTRY))
        raise ValueError(
            f"Unsupported forecasting model: {model_name}. Supported models: {supported}"
        )

    model_kwargs = {
        **_load_model_adapter_config().get(model_key, {}),
        **overrides,
    }
    return _FORECASTER_REGISTRY[model_key](**model_kwargs)


def model_supports_protocol(model_name: str, protocol_type: ProtocolType) -> bool:
    return get_forecaster(model_name).supports_protocol(protocol_type)


def is_placeholder_model(model_name: str) -> bool:
    return bool(get_forecaster(model_name).is_placeholder_model)
