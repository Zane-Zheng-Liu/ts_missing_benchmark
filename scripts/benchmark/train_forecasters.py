"""Train forecasting baselines with the shared chronological benchmark protocol.

Supports:
  - EXP-2 (`train_clean`): train on `dataset/forecasting/not_missing/*.csv`
  - EXP-1 (`train_imputed`): train+checkpoint per imputed CSV variant
    (model × dataset × lookback × imputation_method)
  - EXP-5 (`train_imputed` multi-ratio): Zero imputation control
    (model × dataset × lookback × ratio × zero_imputation)
  - EXP-3 (`train_imputed` multi-scenario): Best-IMP / without_imputation tracks
    (model × dataset × lookback × missing_type × imputer × ratio)
  - EXP-4 (`train_imputed` multi-ratio): Block-missing Best-IMP /
    without_imputation tracks
  - EXP-6 (`train_imputed` natural): raw natural_missing for aware models;
    SAITS natural_missing_imputed for non-missing models
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ts_missing_benchmark.data.data_source import LocalDataSource, VariantQuery
from ts_missing_benchmark.training import IN_REPO_TRAINABLE_MODELS, train_forecaster
from ts_missing_benchmark.training.forecasting import (
    _normalize_imputation_key,
    _normalize_missing_ratio,
    _normalize_missing_type,
    checkpoint_path,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "model_training.yaml"
DEFAULT_GROUPS = REPO_ROOT / "config" / "model_groups.yaml"

TRAINABLE_PHASES = frozenset({"train_clean", "train_imputed"})


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _active_models_by_group(groups: dict) -> dict[str, list[str]]:
    return {
        group_name: [
            str(model["id"])
            for model in group["models"]
            if str(model.get("status", "")).lower() == "active"
        ]
        for group_name, group in groups.items()
        if isinstance(group, dict) and "models" in group
    }


def _experiment_models(
    scope: dict,
    active_by_group: dict[str, list[str]],
) -> list[str]:
    if scope.get("model_ids"):
        return [str(model_id).strip().lower() for model_id in scope["model_ids"]]
    group_names = scope.get("model_groups") or [scope["model_group"]]
    return sorted({model for group in group_names for model in active_by_group[group]})


def _scope_ratios(scope: dict) -> list[str]:
    """Checkpoint/task ratio tags.

    Multi-ratio scopes (EXP-5 ``missing_ratios``) key checkpoints by ratio.
    Single-ratio EXP-1 keeps the legacy path (empty tag) so existing
    ``.../{imputer}/lookback_*.pth`` files remain valid; the scalar
    ``missing_ratio`` is still used when loading CSVs.
    """
    if "missing_ratios" in scope and scope["missing_ratios"] is not None:
        return [_normalize_missing_ratio(r) for r in scope["missing_ratios"]]
    return [""]


def _scope_missing_types(scope: dict) -> list[str]:
    if "missing_types" in scope and scope["missing_types"] is not None:
        return [_normalize_missing_type(str(name)) for name in scope["missing_types"]]
    if scope.get("missing_type"):
        return [_normalize_missing_type(str(scope["missing_type"]))]
    return [""]


def _scope_tracks(scope: dict, active_by_group: dict[str, list[str]]) -> list[dict]:
    tracks = scope.get("tracks")
    if tracks:
        return list(tracks)
    return [
        {
            "imputation_methods": scope["imputation_methods"],
            "model_ids": _experiment_models(scope, active_by_group),
        }
    ]


def _assert_trainable_scopes(config: dict, experiment_ids: list[str]) -> None:
    for experiment_id in experiment_ids:
        if experiment_id not in config["experiment_scope"]:
            raise KeyError(f"Unknown experiment scope: {experiment_id}")
        scope = config["experiment_scope"][experiment_id]
        phase = str(scope.get("phase", "train_clean")).strip().lower()
        if phase not in TRAINABLE_PHASES:
            raise ValueError(
                f"Experiment {experiment_id!r} has phase={phase!r} and is not trainable. "
                f"Supported phases: {sorted(TRAINABLE_PHASES)}."
            )


def _resolve_training_config(
    *,
    common: dict,
    model_config: dict,
    base_dataset: str,
) -> dict:
    """Merge common + model config, then apply optional per-dataset overrides.

    Use ``dataset_overrides`` in ``config/model_training.yaml`` so expensive
    settings like ``batch_size: 1`` apply only to OOM-prone datasets (e.g.
    electricity), not every run of that model.
    """
    training = {**common, **model_config}
    overrides = training.pop("dataset_overrides", None) or {}
    dataset_key = str(base_dataset).strip()
    dataset_cfg = overrides.get(dataset_key) or overrides.get(dataset_key.lower())
    if isinstance(dataset_cfg, dict):
        training.update(dataset_cfg)
    training.pop("backend", None)
    training.pop("train", None)
    training.pop("pretrained_checkpoint", None)
    training.pop("repo_root", None)
    training.pop("config", None)
    training.pop("dataset_overrides", None)
    return training


def _build_tasks(
    config: dict,
    groups: dict,
    *,
    experiment_ids: list[str],
    requested_models: set[str] | None,
) -> list[tuple[str, str, int, str, str, str, str]]:
    """Return tasks as (model_id, dataset, lookback, imputer, ratio, missing_type, source_type)."""
    _assert_trainable_scopes(config, experiment_ids)
    active_by_group = _active_models_by_group(groups)
    tasks: set[tuple[str, str, int, str, str, str, str]] = set()
    for experiment_id in experiment_ids:
        scope = config["experiment_scope"][experiment_id]
        phase = str(scope.get("phase", "train_clean")).strip().lower()
        if phase == "train_clean":
            models = _experiment_models(scope, active_by_group)
            if requested_models is not None:
                models = [model for model in models if model in requested_models]
            for model_id in models:
                for dataset in scope["datasets"]:
                    for lookback in scope["lookbacks"]:
                        tasks.add((model_id, str(dataset), int(lookback), "", "", "", ""))
            continue
        ratios = _scope_ratios(scope)
        missing_types = _scope_missing_types(scope)
        for track in _scope_tracks(scope, active_by_group):
            models = [str(m).strip().lower() for m in track["model_ids"]]
            if requested_models is not None:
                models = [model for model in models if model in requested_models]
            source_type = str(
                track.get("source_type") or scope.get("source_type") or "preprocess_missing"
            )
            imputers = [
                _normalize_imputation_key(str(name))
                for name in track["imputation_methods"]
            ]
            for model_id in models:
                for dataset in scope["datasets"]:
                    for lookback in scope["lookbacks"]:
                        for imputer in imputers:
                            if not imputer and source_type != "natural_missing":
                                raise ValueError(
                                    f"Imputation method produced empty key in {experiment_id}"
                                )
                            for ratio in ratios:
                                for missing_type in missing_types:
                                    tasks.add(
                                        (
                                            model_id,
                                            str(dataset),
                                            int(lookback),
                                            imputer,
                                            ratio,
                                            missing_type,
                                            source_type,
                                        )
                                    )
    return sorted(tasks)


def _checkpoint_complete(
    checkpoint_root: Path,
    *,
    model_id: str,
    base_dataset: str,
    lookback: int,
    horizon: int,
    seed: int,
    imputation_method: str = "",
    missing_ratio: str = "",
    missing_type: str = "",
    require_epoch_history: bool = False,
) -> Path | None:
    path = checkpoint_path(
        checkpoint_root,
        model_id=model_id,
        base_dataset=base_dataset,
        lookback=lookback,
        horizon=horizon,
        seed=seed,
        imputation_method=imputation_method or None,
        missing_ratio=missing_ratio or None,
        missing_type=missing_type or None,
    )
    meta = path.with_suffix(".json")
    if not (path.is_file() and path.stat().st_size > 0 and meta.is_file()):
        return None
    if require_epoch_history:
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:
            return None
        history = payload.get("epoch_history")
        if not isinstance(history, list) or not history:
            return None
        history_csv = path.with_suffix(".history.csv")
        if not history_csv.is_file():
            return None
    return path


def _is_pretrained_eval_only(model_config: dict) -> bool:
    if model_config.get("train") is False:
        return True
    return bool(model_config.get("pretrained_checkpoint")) and str(
        model_config.get("backend", "")
    ).lower() == "official"


def _load_training_dataset(
    source: LocalDataSource,
    *,
    base_dataset: str,
    imputation_method: str,
    missing_ratio: str,
    missing_type: str,
    scope: dict,
    source_type: str = "preprocess_missing",
) -> object:
    if source_type == "natural_missing":
        return source.load_resolved(source.resolve_natural(base_dataset))
    if not imputation_method:
        return source.load_resolved(source.resolve_clean(base_dataset))
    if source_type == "natural_missing_imputed":
        resolved = source.resolve(
            VariantQuery(
                base_dataset=base_dataset,
                source_type="natural_missing_imputed",
                imputation_method=imputation_method,
            )
        )
        return source.load_resolved(resolved)
    ratio_value: float | str | None
    if missing_ratio:
        ratio_value = float(missing_ratio)
    elif scope.get("missing_ratio") is not None:
        ratio_value = float(scope["missing_ratio"])
    else:
        raise ValueError(
            f"Missing ratio required to load imputed dataset for {base_dataset}/{imputation_method}"
        )
    resolved_missing_type = missing_type or str(scope.get("missing_type", "subsequence_missing"))
    resolved = source.resolve(
        VariantQuery(
            base_dataset=base_dataset,
            source_type="preprocess_missing",
            missing_type=resolved_missing_type,
            missing_ratio=ratio_value,
            imputation_method=imputation_method,
        )
    )
    return source.load_resolved(resolved)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument(
        "--experiment-ids",
        nargs="+",
        default=["exp_2"],
        help="Trainable experiment ids (default: exp_2).",
    )
    parser.add_argument("--model-ids", nargs="*", default=None)
    parser.add_argument(
        "--missing-ratios",
        nargs="*",
        default=None,
        help="Optional missing-ratio filter for multi-ratio experiments.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Retrain even when a complete checkpoint already exists.",
    )
    parser.add_argument(
        "--require-epoch-history",
        action="store_true",
        help=(
            "Treat checkpoints without epoch_history/.history.csv as incomplete "
            "(recommended for EXP-3 process logging)."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = _load_yaml(args.config)
    groups = _load_yaml(args.model_groups)
    protocol = config["training_protocol"]
    common = config["common"]
    requested = (
        {str(model).strip().lower() for model in args.model_ids}
        if args.model_ids
        else None
    )
    tasks = _build_tasks(
        config,
        groups,
        experiment_ids=args.experiment_ids,
        requested_models=requested,
    )
    if args.missing_ratios is not None:
        requested_ratios = {
            _normalize_missing_ratio(value) for value in args.missing_ratios
        }
        tasks = [task for task in tasks if task[4] in requested_ratios]
        if not tasks:
            raise ValueError(
                f"No training tasks matched missing ratios {sorted(requested_ratios)}"
            )
    source = LocalDataSource(repo_root=REPO_ROOT)
    checkpoint_root = REPO_ROOT / protocol["checkpoint_root"]
    manifest_path = REPO_ROOT / protocol["checkpoint_manifest"]
    horizon = int(protocol["horizon"])
    seed = int(protocol["seed"])
    scopes = {eid: config["experiment_scope"][eid] for eid in args.experiment_ids}
    require_epoch_history = bool(args.require_epoch_history) or any(
        str(eid).strip().lower() in {"exp_3", "exp_4", "exp_6"}
        for eid in args.experiment_ids
    )

    print(
        f"training_experiment_ids={list(args.experiment_ids)} "
        f"training_tasks={len(tasks)} seed={seed} horizon={horizon} "
        f"skip_existing={not args.overwrite} "
        f"require_epoch_history={require_epoch_history}",
        flush=True,
    )
    reported_pretrained: set[str] = set()
    completed = 0
    skipped = 0
    skipped_pretrained = 0
    failed = 0
    failure_log = REPO_ROOT / "logs" / "train_failures.log"
    failure_log.parent.mkdir(parents=True, exist_ok=True)

    def _scope_for_task(imputation_method: str) -> dict:
        if not imputation_method:
            return scopes[args.experiment_ids[0]]
        for scope in scopes.values():
            if str(scope.get("phase", "")).lower() == "train_imputed":
                return scope
        raise KeyError("No train_imputed scope available for imputed task")

    for index, (
        model_id,
        base_dataset,
        lookback,
        imputation_method,
        missing_ratio,
        missing_type,
        source_type,
    ) in enumerate(tasks, start=1):
        try:
            model_config = config["models"].get(model_id)
            if model_config is None:
                raise KeyError(f"Missing training config for active model {model_id!r}")
            backend = str(model_config["backend"])
            imp_tag = imputation_method or "not_missing"
            ratio_tag = missing_ratio or "-"
            type_tag = missing_type or "-"
            print(
                f"[{index}/{len(tasks)}] model={model_id} dataset={base_dataset} "
                f"lookback={lookback} type={type_tag} imputer={imp_tag} ratio={ratio_tag}",
                flush=True,
            )
            if _is_pretrained_eval_only(model_config):
                if model_id not in reported_pretrained:
                    ckpt = model_config.get("pretrained_checkpoint", "")
                    print(
                        f"skip model={model_id}: no in-repo retrain; evaluation uses "
                        f"official pretrained weights under benchmark lookback/horizon/seed "
                        f"(checkpoint={ckpt})",
                        flush=True,
                    )
                    reported_pretrained.add(model_id)
                skipped_pretrained += 1
                continue
            existing = None if args.overwrite else _checkpoint_complete(
                checkpoint_root,
                model_id=model_id,
                base_dataset=base_dataset,
                lookback=lookback,
                horizon=horizon,
                seed=seed,
                imputation_method=imputation_method,
                missing_ratio=missing_ratio,
                missing_type=missing_type,
                # Official S4M wrapper does not emit in-repo epoch_history sidecars.
                require_epoch_history=require_epoch_history and model_id != "s4m",
            )
            if existing is not None:
                print(f"skip existing checkpoint={existing}", flush=True)
                skipped += 1
                continue
            if model_id == "s4m":
                # Clean EXP-2, raw missing EXP-3/4, or natural-missing EXP-6.
                if source_type == "natural_missing":
                    s4m_source = "natural_missing"
                elif imputation_method == "without_imputation":
                    s4m_source = "preprocess_missing"
                elif not imputation_method:
                    s4m_source = "not_missing"
                else:
                    raise ValueError(
                        "S4M official trainer supports only not_missing, "
                        f"without_imputation, or natural_missing; got "
                        f"imputation_method={imputation_method!r} source_type={source_type!r}."
                    )
                command = [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "benchmark" / "train_s4m.py"),
                    "--base-dataset",
                    base_dataset,
                    "--seq-len",
                    str(lookback),
                    "--pred-len",
                    str(horizon),
                    "--source-type",
                    s4m_source,
                ]
                if s4m_source == "preprocess_missing":
                    scope = _scope_for_task(imputation_method)
                    ratio_value = (
                        float(missing_ratio)
                        if missing_ratio
                        else float(scope.get("missing_ratio", 0.3))
                    )
                    command.extend(
                        [
                            "--missing-type",
                            missing_type or str(scope.get("missing_type", "subsequence_missing")),
                            "--missing-ratio",
                            str(ratio_value),
                        ]
                    )
                print(" ".join(command), flush=True)
                if not args.dry_run:
                    subprocess.run(command, cwd=REPO_ROOT, check=True)
                completed += 1
                continue
            if backend != "in_repo":
                raise ValueError(f"Unsupported training backend {backend!r} for {model_id!r}")
            if model_id not in IN_REPO_TRAINABLE_MODELS:
                raise ValueError(f"No in-repo training implementation for {model_id!r}")
            training = _resolve_training_config(
                common=common,
                model_config=model_config,
                base_dataset=base_dataset,
            )
            device = str(args.device or training.pop("device", "cpu"))
            print(
                f"train model={model_id} dataset={base_dataset} lookback={lookback} "
                f"horizon={horizon} type={type_tag} imputer={imp_tag} ratio={ratio_tag} "
                f"lr={training['learning_rate']} epochs={training['max_epochs']} "
                f"batch={training['batch_size']} device={device}",
                flush=True,
            )
            if args.dry_run:
                continue
            try:
                import torch

                if str(device).startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - best-effort cleanup only
                pass
            dataset = _load_training_dataset(
                source,
                base_dataset=base_dataset,
                imputation_method=imputation_method,
                missing_ratio=missing_ratio,
                missing_type=missing_type,
                scope=_scope_for_task(imputation_method),
                source_type=source_type,
            )
            timestamps = getattr(dataset, "timestamps", None)
            result = train_forecaster(
                model_id=model_id,
                values=dataset.values,
                base_dataset=base_dataset,
                lookback=lookback,
                horizon=horizon,
                seed=seed,
                split=protocol["split"],
                training=training,
                checkpoint_root=checkpoint_root,
                manifest_path=manifest_path,
                device=device,
                imputation_method=imputation_method or None,
                missing_ratio=missing_ratio or None,
                missing_type=missing_type or None,
                timestamps=timestamps,
            )
            completed += 1
            print(
                f"saved={result.checkpoint_path} best_epoch={result.best_epoch} "
                f"val_mse={result.best_val_mse:.6f} val_mae={result.best_val_mae:.6f} "
                f"progress_done={completed} skipped={skipped} "
                f"skipped_pretrained={skipped_pretrained} failed={failed}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - keep long runs alive after per-task failures
            failed += 1
            message = (
                f"FAILED model={model_id} dataset={base_dataset} lookback={lookback} "
                f"type={missing_type or '-'} imputer={imputation_method or 'not_missing'} "
                f"ratio={missing_ratio or '-'} error={type(exc).__name__}: {exc}"
            )
            print(message, flush=True)
            with failure_log.open("a", encoding="utf-8") as handle:
                handle.write(message + "\n")
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - best-effort cleanup only
                pass
            continue
    print(
        f"training_finished completed={completed} skipped={skipped} "
        f"skipped_pretrained={skipped_pretrained} failed={failed} total={len(tasks)}",
        flush=True,
    )
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
