from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ts_missing_benchmark.forecasting.registry import get_forecaster

IN_REPO_TRAINABLE_MODELS = frozenset(
    {
        "astg",
        "cgtfra",
        "channel_tokenformer",
        "condygnet",
        "dlinear",
        "itransformer",
        "mixlinear",
        "moses",
        "ode_rnn",
        "patchtst",
        "phat",
        "sempo",
        "softs",
        "srsnet",
        "timebridge",
        "timees",
        "timemixer",
        "timeperceiver",
        "timesnet",
        "vpnet",
    }
)
MANIFEST_TRAINED_MODELS = IN_REPO_TRAINABLE_MODELS | {"s4m"}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def _normalize_imputation_key(imputation_method: str | None) -> str:
    """Registry-style imputer id, or empty string for clean / not_missing training."""
    if imputation_method is None:
        return ""
    text = str(imputation_method).strip()
    if not text or text.lower() in {"none", "nan", "not_missing", "clean"}:
        return ""
    from ts_missing_benchmark.data.data_source import VariantQuery

    return VariantQuery(
        base_dataset="_",
        imputation_method=text,
    ).normalized().imputation_method or text


def _normalize_missing_ratio(missing_ratio: float | str | None) -> str:
    """Canonical ratio tag (e.g. '0.3'), or empty when unused (clean / single-ratio legacy)."""
    if missing_ratio is None:
        return ""
    text = str(missing_ratio).strip()
    if not text or text.lower() in {"nan", "none", "natural"}:
        return ""
    return format(float(text), "g")


def _normalize_missing_type(missing_type: str | None) -> str:
    """Canonical missing-type tag, or empty when unused (clean / EXP-1 legacy paths)."""
    if missing_type is None:
        return ""
    text = str(missing_type).strip()
    if not text or text.lower() in {"nan", "none", "not_missing", "clean"}:
        return ""
    return text


def checkpoint_path(
    root: Path,
    *,
    model_id: str,
    base_dataset: str,
    lookback: int,
    horizon: int,
    seed: int,
    imputation_method: str | None = None,
    missing_ratio: float | str | None = None,
    missing_type: str | None = None,
) -> Path:
    filename = f"lookback_{lookback}_horizon_{horizon}_seed_{seed}.pth"
    imputer = _normalize_imputation_key(imputation_method)
    ratio = _normalize_missing_ratio(missing_ratio)
    mtype = _normalize_missing_type(missing_type)
    base = root / model_id / base_dataset
    if mtype:
        base = base / mtype
    if imputer and ratio:
        return base / imputer / f"ratio_{ratio}" / filename
    if imputer:
        return base / imputer / filename
    return base / filename


def update_checkpoint_manifest(
    manifest_path: Path,
    *,
    model_id: str,
    base_dataset: str,
    lookback: int,
    horizon: int,
    seed: int,
    path: Path,
    imputation_method: str | None = None,
    missing_ratio: float | str | None = None,
    missing_type: str | None = None,
) -> None:
    columns = [
        "model_id",
        "base_dataset",
        "missing_type",
        "imputation_method",
        "missing_ratio",
        "lookback",
        "horizon",
        "seed",
        "checkpoint_path",
    ]
    imputer = _normalize_imputation_key(imputation_method)
    ratio = _normalize_missing_ratio(missing_ratio)
    mtype = _normalize_missing_type(missing_type)
    row = {
        "model_id": model_id,
        "base_dataset": base_dataset,
        "missing_type": mtype,
        "imputation_method": imputer,
        "missing_ratio": ratio,
        "lookback": int(lookback),
        "horizon": int(horizon),
        "seed": int(seed),
        "checkpoint_path": str(path),
    }
    if manifest_path.is_file():
        frame = pd.read_csv(manifest_path)
        if "imputation_method" not in frame.columns:
            frame["imputation_method"] = ""
        if "missing_ratio" not in frame.columns:
            frame["missing_ratio"] = ""
        if "missing_type" not in frame.columns:
            frame["missing_type"] = ""
        frame["imputation_method"] = frame["imputation_method"].fillna("").astype(str)
        frame["missing_ratio"] = frame["missing_ratio"].fillna("").astype(str)
        frame["missing_type"] = frame["missing_type"].fillna("").astype(str)
    else:
        frame = pd.DataFrame(columns=columns)
    key = (
        frame["model_id"].astype(str).eq(model_id)
        & frame["base_dataset"].astype(str).eq(base_dataset)
        & frame["missing_type"].astype(str).eq(mtype)
        & frame["imputation_method"].astype(str).eq(imputer)
        & frame["missing_ratio"].astype(str).eq(ratio)
        & frame["lookback"].astype(int).eq(int(lookback))
        & frame["horizon"].astype(int).eq(int(horizon))
        & frame["seed"].astype(int).eq(int(seed))
    ) if not frame.empty else np.zeros(0, dtype=bool)
    frame = frame.loc[~key]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    frame[columns].sort_values(columns[:-1]).to_csv(tmp_manifest, index=False)
    tmp_manifest.replace(manifest_path)


class ForecastWindowDataset:
    def __init__(
        self,
        values: np.ndarray,
        observed_mask: np.ndarray,
        *,
        origins: np.ndarray,
        lookback: int,
        horizon: int,
    ) -> None:
        self.values = values
        self.observed_mask = observed_mask
        self.origins = origins
        self.lookback = lookback
        self.horizon = horizon

    def __len__(self) -> int:
        return int(len(self.origins))

    def __getitem__(self, index: int) -> tuple[Any, Any, Any, Any]:
        import torch

        origin = int(self.origins[index])
        x_slice = slice(origin - self.lookback, origin)
        y_slice = slice(origin, origin + self.horizon)
        return (
            torch.from_numpy(self.values[x_slice]).float(),
            torch.from_numpy(self.observed_mask[x_slice]).float(),
            torch.from_numpy(self.values[y_slice]).float(),
            torch.from_numpy(self.observed_mask[y_slice]).float(),
        )


def _normalize_with_train_stats(
    values: np.ndarray,
    *,
    train_end: int,
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.isfinite(values)
    train_values = values[:train_end]
    mean = np.nanmean(train_values, axis=0, keepdims=True)
    std = np.nanstd(train_values, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0)
    normalized = (values - mean) / std
    normalized = np.nan_to_num(normalized, nan=0.0).astype(np.float32)
    return normalized, observed


def _origins(start: int, end: int, *, lookback: int, horizon: int) -> np.ndarray:
    first = max(start, lookback)
    stop = end - horizon + 1
    return np.arange(first, max(first, stop), dtype=np.int64)


def _forward(
    adapter: object,
    model_id: str,
    x: Any,
    mask: Any,
    horizon: int,
    *,
    return_aux: bool = False,
) -> Any:
    x_np = x.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy().astype(bool)
    if model_id in {"astg", "moses", "ode_rnn", "channel_tokenformer", "timeperceiver"}:
        inputs = adapter.preprocess(x_np, horizon=horizon, input_mask=mask_np)
        return adapter._model(inputs["values"], inputs["mask"])
    if model_id == "sempo":
        inputs = adapter.preprocess(x_np, horizon=horizon)
        outputs, _ = adapter._model(
            inputs["x_enc"],
            inputs["x_mark_enc"],
            inputs["x_dec"],
            inputs["x_mark_dec"],
        )
        return adapter.select_horizon_output(outputs, horizon)
    if model_id == "condygnet":
        inputs = adapter.preprocess(x_np, horizon=horizon)
        outputs, _aux = adapter._model(
            inputs["x_enc"],
            inputs["x_mark_enc"],
            inputs["x_dec"],
            inputs["x_mark_dec"],
        )
        return outputs
    if model_id == "cgtfra":
        inputs = adapter.preprocess(x_np, horizon=horizon)
        outputs, attns, adj = adapter._model(
            inputs["x_enc"],
            inputs["x_mark_enc"],
            inputs["x_dec"],
            inputs["x_mark_dec"],
        )
        if return_aux:
            return outputs, {"attns": attns, "adj": adj}
        return outputs
    if model_id == "timees":
        inputs = adapter.preprocess(x_np, horizon=horizon)
        results, _spectrum = adapter._model(
            inputs["x"],
            inputs["x_index"],
            inputs["y_index"],
            inputs["x_mark"],
            inputs["y_mark"],
        )
        results = results.permute(0, 2, 1)
        return results[:, -horizon:, :]
    inputs = adapter.preprocess(x_np, horizon=horizon)
    return adapter._model(inputs["inputs"])


def _masked_metrics(prediction: Any, target: Any, target_mask: Any) -> tuple[Any, Any]:
    import torch

    valid = target_mask.bool()
    if not torch.any(valid):
        raise ValueError("Training window contains no observed forecast targets.")
    error = prediction[valid] - target[valid]
    return torch.mean(error.square()), torch.mean(torch.abs(error))


@dataclass(frozen=True)
class TrainingResult:
    checkpoint_path: Path
    best_epoch: int
    best_val_mse: float
    best_val_mae: float
    train_windows: int
    val_windows: int


def train_forecaster(
    *,
    model_id: str,
    values: np.ndarray,
    base_dataset: str,
    lookback: int,
    horizon: int,
    seed: int,
    split: dict[str, float],
    training: dict[str, Any],
    checkpoint_root: Path,
    manifest_path: Path,
    device: str = "cpu",
    imputation_method: str | None = None,
    missing_ratio: float | str | None = None,
    missing_type: str | None = None,
    target_channel: int | None = None,
    timestamps: Any | None = None,
) -> TrainingResult:
    import torch
    from torch.utils.data import DataLoader

    model_id = model_id.strip().lower()
    if model_id not in IN_REPO_TRAINABLE_MODELS:
        raise ValueError(
            f"{model_id!r} is not supported by the in-repo trainer. "
            "Use the official S4M training wrapper."
        )
    set_global_seed(seed)
    total = int(values.shape[0])
    train_end = int(total * float(split["train_ratio"]))
    val_end = train_end + int(total * float(split["val_ratio"]))
    normalized, observed = _normalize_with_train_stats(values, train_end=train_end)
    resolved_target_channel = target_channel
    if resolved_target_channel is not None:
        resolved_target_channel = int(resolved_target_channel)
        if resolved_target_channel < 0:
            resolved_target_channel += int(values.shape[1])
        if not 0 <= resolved_target_channel < int(values.shape[1]):
            raise IndexError(
                f"target_channel={target_channel} is out of range for "
                f"{values.shape[1]} channels"
            )
    if model_id not in {
        "astg",
        "moses",
        "ode_rnn",
        "channel_tokenformer",
        "timeperceiver",
    } and not observed.all():
        raise ValueError(f"{model_id} requires complete training data without NaN.")

    train_origins = _origins(0, train_end, lookback=lookback, horizon=horizon)
    val_origins = _origins(train_end, val_end, lookback=lookback, horizon=horizon)
    if not len(train_origins) or not len(val_origins):
        raise ValueError(
            f"Insufficient samples for lookback={lookback}, horizon={horizon}: "
            f"train_windows={len(train_origins)}, val_windows={len(val_origins)}"
        )
    train_data = ForecastWindowDataset(
        normalized,
        observed,
        origins=train_origins,
        lookback=lookback,
        horizon=horizon,
    )
    val_data = ForecastWindowDataset(
        normalized,
        observed,
        origins=val_origins,
        lookback=lookback,
        horizon=horizon,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=0,
    )

    adapter = get_forecaster(model_id, checkpoint_path=None, device=device)
    if hasattr(adapter, "configure_series"):
        series_kwargs: dict[str, Any] = {}
        if model_id in {"condygnet", "timees"}:
            series_kwargs["train_values"] = normalized[:train_end]
        if timestamps is not None and model_id == "timees":
            series_kwargs["timestamps"] = timestamps
        if series_kwargs:
            adapter.configure_series(**series_kwargs)
    use_amp = bool(training.get("use_amp", False)) and str(device).startswith("cuda")
    amp_device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    amp_dtype = torch.float16
    if use_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    first_x, first_mask, _, _ = next(iter(train_loader))
    with torch.autocast(device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp):
        _forward(adapter, model_id, first_x, first_mask, horizon)
    if use_amp:
        torch.cuda.empty_cache()
    model = adapter._model
    model.train()
    optimizer_name = str(training.get("optimizer", "Adam")).lower()
    optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )
    # GradScaler only for fp16; bf16 does not need loss scaling.
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    best_state: dict[str, Any] | None = None
    best_epoch = 0
    best_mse = float("inf")
    best_mae = float("inf")
    stale_epochs = 0
    max_epochs = int(training["max_epochs"])
    patience = int(training["patience"])
    clip_grad = float(training.get("gradient_clip", 0.0))
    epoch_history: list[dict[str, Any]] = []
    cgtfra_lambda = float(getattr(adapter, "Lambda", training.get("Lambda", 1.0)))
    cgtfra_loss_type = str(getattr(adapter, "loss_type", training.get("loss_type", "kl")))

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_squared = 0.0
        train_absolute = 0.0
        train_count = 0
        for x, x_mask, y, y_mask in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp
            ):
                if model_id == "cgtfra":
                    prediction, aux = _forward(
                        adapter, model_id, x, x_mask, horizon, return_aux=True
                    )
                else:
                    prediction = _forward(adapter, model_id, x, x_mask, horizon)
                target = y.to(prediction.device)
                target_mask = y_mask.to(prediction.device)
                if resolved_target_channel is not None:
                    channel_slice = slice(
                        resolved_target_channel, resolved_target_channel + 1
                    )
                    prediction = prediction[..., channel_slice]
                    target = target[..., channel_slice]
                    target_mask = target_mask[..., channel_slice]
                mse_loss, batch_mae = _masked_metrics(prediction, target, target_mask)
                if model_id == "cgtfra":
                    from ts_missing_benchmark.forecasting.adapters.cgtfra import (
                        cgtfra_cal_loss,
                    )

                    valid = target_mask.bool()
                    l1_loss = torch.mean(torch.abs(prediction[valid] - target[valid]))
                    cal = cgtfra_cal_loss(
                        aux["attns"],
                        aux["adj"],
                        e_layers=int(
                            getattr(adapter, "defaults", {}).get("e_layers", 1)
                        ),
                        loss_type=cgtfra_loss_type,
                    )
                    loss = l1_loss + cgtfra_lambda * cal
                else:
                    loss = mse_loss
            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
            batch_count = int(target_mask.bool().sum().item())
            train_squared += float(mse_loss.detach().item()) * batch_count
            train_absolute += float(batch_mae.detach().item()) * batch_count
            train_count += batch_count

        train_mse = train_squared / train_count
        train_mae = train_absolute / train_count

        model.eval()
        val_squared = 0.0
        val_absolute = 0.0
        val_count = 0
        with torch.no_grad():
            for x, x_mask, y, y_mask in val_loader:
                with torch.autocast(
                    device_type=amp_device_type, dtype=amp_dtype, enabled=use_amp
                ):
                    prediction = _forward(adapter, model_id, x, x_mask, horizon)
                target = y.to(prediction.device)
                valid = y_mask.to(prediction.device).bool()
                if resolved_target_channel is not None:
                    channel_slice = slice(
                        resolved_target_channel, resolved_target_channel + 1
                    )
                    prediction = prediction[..., channel_slice]
                    target = target[..., channel_slice]
                    valid = valid[..., channel_slice]
                error = prediction[valid].float() - target[valid].float()
                val_squared += float(error.square().sum().item())
                val_absolute += float(error.abs().sum().item())
                val_count += int(valid.sum().item())
        val_mse = val_squared / val_count
        val_mae = val_absolute / val_count
        is_best = val_mse < best_mse - float(training.get("min_delta", 0.0))
        epoch_history.append(
            {
                "epoch": epoch,
                "train_mse": float(train_mse),
                "train_mae": float(train_mae),
                "val_mse": float(val_mse),
                "val_mae": float(val_mae),
                "is_best": bool(is_best),
            }
        )
        print(
            f"epoch={epoch}/{max_epochs} model={model_id} dataset={base_dataset} "
            f"lookback={lookback} train_mse={train_mse:.6f} "
            f"train_mae={train_mae:.6f} val_mse={val_mse:.6f} "
            f"val_mae={val_mae:.6f}",
            flush=True,
        )
        if is_best:
            best_mse = val_mse
            best_mae = val_mae
            best_epoch = epoch
            if model_id == "timees" and hasattr(adapter, "checkpoint_payload"):
                best_state = adapter.checkpoint_payload()
            else:
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    if not epoch_history:
        raise RuntimeError("Training finished without recording epoch_history.")
    imputer_key = _normalize_imputation_key(imputation_method)
    ratio_key = _normalize_missing_ratio(missing_ratio)
    missing_type_key = _normalize_missing_type(missing_type)
    output_path = checkpoint_path(
        checkpoint_root,
        model_id=model_id,
        base_dataset=base_dataset,
        lookback=lookback,
        horizon=horizon,
        seed=seed,
        imputation_method=imputer_key or None,
        missing_ratio=ratio_key or None,
        missing_type=missing_type_key or None,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic write: avoid truncated .pth if the process dies mid-save.
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(best_state, tmp_path)
    tmp_path.replace(output_path)
    metadata_path = output_path.with_suffix(".json")
    metadata_tmp = metadata_path.with_suffix(".json.tmp")
    metadata_payload = {
        "model_id": model_id,
        "base_dataset": base_dataset,
        "missing_type": missing_type_key,
        "imputation_method": imputer_key,
        "missing_ratio": ratio_key,
        "target_channel": resolved_target_channel,
        "lookback": lookback,
        "horizon": horizon,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_mse": best_mse,
        "best_val_mae": best_mae,
        "epochs_run": len(epoch_history),
        "early_stopped": len(epoch_history) < max_epochs,
        "epoch_history": epoch_history,
        "training": training,
        "split": split,
    }
    metadata_tmp.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    metadata_tmp.replace(metadata_path)
    history_csv = output_path.with_suffix(".history.csv")
    history_lines = ["epoch,train_mse,train_mae,val_mse,val_mae,is_best"]
    history_lines.extend(
        f"{row['epoch']},{row['train_mse']:.8f},{row['train_mae']:.8f},"
        f"{row['val_mse']:.8f},{row['val_mae']:.8f},{int(row['is_best'])}"
        for row in epoch_history
    )
    history_csv.write_text("\n".join(history_lines) + "\n", encoding="utf-8")
    update_checkpoint_manifest(
        manifest_path,
        model_id=model_id,
        base_dataset=base_dataset,
        lookback=lookback,
        horizon=horizon,
        seed=seed,
        path=output_path,
        imputation_method=imputer_key or None,
        missing_ratio=ratio_key or None,
        missing_type=missing_type_key or None,
    )
    return TrainingResult(
        checkpoint_path=output_path,
        best_epoch=best_epoch,
        best_val_mse=best_mse,
        best_val_mae=best_mae,
        train_windows=len(train_origins),
        val_windows=len(val_origins),
    )
