"""Collect per-epoch training histories into one CSV.

Reads ``*.history.csv`` sidecars (and fallback ``epoch_history`` in ``*.json``)
under ``checkpoints/forecasting/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "checkpoints" / "forecasting"
DEFAULT_OUT = REPO_ROOT / "outputs" / "benchmark_results" / "exp3" / "training_epoch_history.csv"


def _rows_from_history_csv(path: Path) -> list[dict]:
    frame = pd.read_csv(path)
    meta_path = path.with_suffix("").with_suffix(".json")
    # path is foo.history.csv -> with_suffix('') -> foo.history ; need foo.json
    meta_path = Path(str(path).removesuffix(".history.csv") + ".json")
    meta: dict = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    rows: list[dict] = []
    for _, row in frame.iterrows():
        rows.append(
            {
                "model_id": meta.get("model_id"),
                "base_dataset": meta.get("base_dataset"),
                "missing_type": meta.get("missing_type"),
                "imputation_method": meta.get("imputation_method"),
                "missing_ratio": meta.get("missing_ratio"),
                "target_channel": meta.get("target_channel"),
                "lookback": meta.get("lookback"),
                "horizon": meta.get("horizon"),
                "seed": meta.get("seed"),
                "epoch": int(row["epoch"]),
                "train_mse": (
                    float(row["train_mse"]) if "train_mse" in row and pd.notna(row["train_mse"]) else None
                ),
                "train_mae": (
                    float(row["train_mae"]) if "train_mae" in row and pd.notna(row["train_mae"]) else None
                ),
                "val_mse": float(row["val_mse"]),
                "val_mae": float(row["val_mae"]),
                "is_best": bool(int(row["is_best"])) if "is_best" in row else False,
                "checkpoint_json": str(meta_path) if meta_path.is_file() else "",
                "history_csv": str(path),
            }
        )
    return rows


def _rows_from_json(path: Path) -> list[dict]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    history = meta.get("epoch_history") or []
    rows: list[dict] = []
    for item in history:
        rows.append(
            {
                "model_id": meta.get("model_id"),
                "base_dataset": meta.get("base_dataset"),
                "missing_type": meta.get("missing_type"),
                "imputation_method": meta.get("imputation_method"),
                "missing_ratio": meta.get("missing_ratio"),
                "target_channel": meta.get("target_channel"),
                "lookback": meta.get("lookback"),
                "horizon": meta.get("horizon"),
                "seed": meta.get("seed"),
                "epoch": int(item["epoch"]),
                "train_mse": (
                    float(item["train_mse"]) if item.get("train_mse") is not None else None
                ),
                "train_mae": (
                    float(item["train_mae"]) if item.get("train_mae") is not None else None
                ),
                "val_mse": float(item["val_mse"]),
                "val_mae": float(item["val_mae"]),
                "is_best": bool(item.get("is_best", False)),
                "checkpoint_json": str(path),
                "history_csv": "",
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--missing-type-only",
        action="store_true",
        help="Keep only rows whose metadata has missing_type (EXP-3 style).",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    seen_json: set[Path] = set()
    for history_path in sorted(args.checkpoint_root.rglob("*.history.csv")):
        rows.extend(_rows_from_history_csv(history_path))
        meta = Path(str(history_path).removesuffix(".history.csv") + ".json")
        if meta.is_file():
            seen_json.add(meta.resolve())
    for meta_path in sorted(args.checkpoint_root.rglob("*.json")):
        if meta_path.resolve() in seen_json:
            continue
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not payload.get("epoch_history"):
            continue
        rows.extend(_rows_from_json(meta_path))

    frame = pd.DataFrame(rows)
    if args.missing_type_only and not frame.empty:
        frame = frame[
            frame["missing_type"].notna()
            & (frame["missing_type"].astype(str).str.len() > 0)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"wrote {args.output} rows={len(frame)}")
    if len(frame):
        n_tasks = (
            frame.groupby(
                [
                    "model_id",
                    "base_dataset",
                    "missing_type",
                    "imputation_method",
                    "missing_ratio",
                    "target_channel",
                    "lookback",
                ],
                dropna=False,
            )
            .ngroups
        )
        print(f"tasks_with_history={n_tasks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
