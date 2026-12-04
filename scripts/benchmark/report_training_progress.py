"""Summarize forecasting training progress (EXP-2 / EXP-1 / EXP-3 / EXP-5)."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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


def _experiment_models(scope: dict, active: dict[str, list[str]]) -> list[str]:
    if scope.get("model_ids"):
        return [str(model_id).strip().lower() for model_id in scope["model_ids"]]
    group_names = scope.get("model_groups") or [scope["model_group"]]
    return sorted({model for group in group_names for model in active[group]})


def _scope_ratios(scope: dict) -> list[str]:
    if "missing_ratios" in scope and scope["missing_ratios"] is not None:
        return [_normalize_missing_ratio(r) for r in scope["missing_ratios"]]
    return [""]


def _scope_missing_types(scope: dict) -> list[str]:
    if "missing_types" in scope and scope["missing_types"] is not None:
        return [_normalize_missing_type(str(name)) for name in scope["missing_types"]]
    if scope.get("missing_type"):
        return [_normalize_missing_type(str(scope["missing_type"]))]
    return [""]


def _scope_tracks(scope: dict, active: dict[str, list[str]]) -> list[dict]:
    tracks = scope.get("tracks")
    if tracks:
        return list(tracks)
    return [
        {
            "imputation_methods": scope["imputation_methods"],
            "model_ids": _experiment_models(scope, active),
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
                f"Experiment {experiment_id!r} has phase={phase!r}; "
                f"supported: {sorted(TRAINABLE_PHASES)}."
            )


def _build_tasks(
    config: dict, groups: dict, experiment_ids: list[str]
) -> list[tuple[str, str, int, str, str, str]]:
    _assert_trainable_scopes(config, experiment_ids)
    active = _active_models_by_group(groups)
    tasks: set[tuple[str, str, int, str, str, str]] = set()
    for experiment_id in experiment_ids:
        scope = config["experiment_scope"][experiment_id]
        phase = str(scope.get("phase", "train_clean")).strip().lower()
        if phase == "train_clean":
            models = _experiment_models(scope, active)
            for model_id in models:
                for dataset in scope["datasets"]:
                    for lookback in scope["lookbacks"]:
                        tasks.add((model_id, str(dataset), int(lookback), "", "", ""))
            continue
        ratios = _scope_ratios(scope)
        missing_types = _scope_missing_types(scope)
        for track in _scope_tracks(scope, active):
            models = [str(m).strip().lower() for m in track["model_ids"]]
            imputers = [
                _normalize_imputation_key(str(name))
                for name in track["imputation_methods"]
            ]
            for model_id in models:
                for dataset in scope["datasets"]:
                    for lookback in scope["lookbacks"]:
                        for imputer in imputers:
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
                                        )
                                    )
    return sorted(tasks)


def _is_pretrained_eval_only(model_config: dict | None) -> bool:
    if not model_config:
        return False
    if model_config.get("train") is False:
        return True
    return bool(model_config.get("pretrained_checkpoint")) and str(
        model_config.get("backend", "")
    ).lower() == "official"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--experiment-ids", nargs="+", default=["exp_2"])
    parser.add_argument("--log-tail", type=Path, default=None)
    args = parser.parse_args()

    config = _load_yaml(args.config)
    groups = _load_yaml(args.model_groups)
    protocol = config["training_protocol"]
    checkpoint_root = REPO_ROOT / protocol["checkpoint_root"]
    horizon = int(protocol["horizon"])
    seed = int(protocol["seed"])
    tasks = _build_tasks(config, groups, args.experiment_ids)
    model_cfgs = config.get("models", {})

    done: list[tuple[str, str, int, str, str, str]] = []
    pending: list[tuple[str, str, int, str, str, str]] = []
    pretrained: list[tuple[str, str, int, str, str, str]] = []
    for model_id, dataset, lookback, imputer, ratio, missing_type in tasks:
        if _is_pretrained_eval_only(model_cfgs.get(model_id)):
            pretrained.append((model_id, dataset, lookback, imputer, ratio, missing_type))
            continue
        path = checkpoint_path(
            checkpoint_root,
            model_id=model_id,
            base_dataset=dataset,
            lookback=lookback,
            horizon=horizon,
            seed=seed,
            imputation_method=imputer or None,
            missing_ratio=ratio or None,
            missing_type=missing_type or None,
        )
        meta = path.with_suffix(".json")
        if path.is_file() and path.stat().st_size > 0 and meta.is_file():
            done.append((model_id, dataset, lookback, imputer, ratio, missing_type))
        else:
            pending.append((model_id, dataset, lookback, imputer, ratio, missing_type))

    trainable = len(done) + len(pending)
    pct = (100.0 * len(done) / trainable) if trainable else 100.0
    print(
        f"training_progress_report time_utc={datetime.now(timezone.utc):%Y-%m-%d %H:%M:%SZ}"
    )
    print(f"experiment_ids={args.experiment_ids}")
    print(
        f"trainable_tasks={trainable} done={len(done)} pending={len(pending)} "
        f"pct={pct:.1f} pretrained_eval_only={len(pretrained)}"
    )
    by_model: dict[str, list[int]] = {}
    for model_id, *_rest in tasks:
        by_model.setdefault(model_id, [0, 0, 0])
    for model_id, *_rest in done:
        by_model[model_id][0] += 1
    for model_id, *_rest in pending:
        by_model[model_id][1] += 1
    for model_id, *_rest in pretrained:
        by_model[model_id][2] += 1
    print("by_model_done/pending[/pretrained]:")
    for model_id in sorted(by_model):
        d, p, pre = by_model[model_id]
        if pre:
            print(f"  {model_id}: pretrained/{pre} (official ckpt at eval; no in-repo .pth)")
        else:
            print(f"  {model_id}: {d}/{d + p}")
    if pending:
        m, d, lb, imp, ratio, mtype = pending[0]
        type_tag = f"/type={mtype}" if mtype else ""
        tag = f"/ratio={ratio}" if ratio else ""
        print(f"next_pending={m}/{d}/lb{lb}{type_tag}/{imp or 'not_missing'}{tag}")
    if args.log_tail and args.log_tail.is_file():
        print("\n--- log_tail ---")
        lines = args.log_tail.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-12:]:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
