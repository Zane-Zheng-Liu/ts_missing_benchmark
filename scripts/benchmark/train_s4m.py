"""Train S4M with the formal benchmark configuration."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ts_missing_benchmark.data.data_source import LocalDataSource, VariantQuery
from ts_missing_benchmark.training.forecasting import (
    checkpoint_path,
    update_checkpoint_manifest,
)

DEFAULT_CONFIG = REPO_ROOT / "config" / "s4m_training.yaml"


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_variant(
    source: LocalDataSource,
    *,
    base_dataset: str,
    source_type: str,
    missing_type: str | None,
    missing_ratio: float | None,
) -> Path:
    resolved = source.resolve(
        VariantQuery(
            base_dataset=base_dataset,
            source_type=source_type,
            missing_type=missing_type,
            missing_ratio=missing_ratio,
            imputation_method="without_imputation" if source_type == "preprocess_missing" else None,
        )
    )
    return resolved.file_path


def _s4m_input_csv(csv_path: Path) -> Path:
    """Official S4M needs date + numeric features only (drop metadata columns)."""
    frame = pd.read_csv(csv_path)
    frame.columns = frame.columns.astype(str).str.strip()
    time_candidates = [c for c in frame.columns if c.lower() in {"date", "time", "timestamp"}]
    time_col = time_candidates[0] if time_candidates else None
    feature_cols = [c for c in frame.columns if c != time_col]
    numeric_cols: list[str] = []
    for column in feature_cols:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.notna().any() and int((converted.isna() & frame[column].notna()).sum()) == 0:
            numeric_cols.append(column)
    if not numeric_cols:
        raise ValueError(f"No numeric feature columns found in {csv_path}")
    out = pd.DataFrame({c: pd.to_numeric(frame[c], errors="coerce") for c in numeric_cols})
    if time_col is None:
        out.insert(0, "date", pd.date_range("1970-01-01", periods=len(frame), freq="s"))
    else:
        out.insert(0, "date", pd.to_datetime(frame[time_col], errors="coerce"))
    needs_rewrite = time_col is None or numeric_cols != feature_cols or time_col != "date"
    if not needs_rewrite:
        return csv_path
    tmp_dir = Path(tempfile.mkdtemp(prefix="s4m_natural_"))
    tmp_path = tmp_dir / csv_path.name
    out.to_csv(tmp_path, index=False)
    return tmp_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train S4M using official repo script.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--base-dataset", default="ETTm1")
    parser.add_argument(
        "--source-type",
        default="preprocess_missing",
        choices=["preprocess_missing", "not_missing", "natural_missing"],
    )
    parser.add_argument("--missing-type", default="point_missing")
    parser.add_argument("--missing-ratio", type=float, default=0.3)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = _load_yaml(args.config)["s4m_training"]
    defaults = dict(cfg["defaults"])
    training_cfg = dict(cfg["training"])
    s4m_repo = REPO_ROOT / cfg["repo_root"]
    run_script = s4m_repo / cfg["run_script"]
    run_checkpoint_root = REPO_ROOT / "checkpoints" / "s4m_runs"

    source = LocalDataSource(repo_root=REPO_ROOT)
    csv_path = _s4m_input_csv(
        _resolve_variant(
            source,
            base_dataset=args.base_dataset,
            source_type=args.source_type,
            missing_type=(args.missing_type if args.source_type == "preprocess_missing" else None),
            missing_ratio=(args.missing_ratio if args.source_type == "preprocess_missing" else None),
        )
    )

    # Infer channel count from CSV columns (exclude timestamp col).
    df_head = pd.read_csv(csv_path, nrows=2)
    df_head.columns = df_head.columns.astype(str).str.strip()
    channels = max(1, len(df_head.columns) - 1)
    batch_size = int(training_cfg["batch_size"])
    print(
        f"s4m_batch_size={batch_size} channels={channels} "
        f"seq_len={args.seq_len}",
        flush=True,
    )

    # Include missing_type/ratio so EXP-3 variants do not overwrite one another
    # under checkpoints/s4m_runs/{model_id}/...
    if args.source_type == "preprocess_missing":
        model_id = (
            f"{args.base_dataset}_{args.seq_len}_{args.pred_len}_"
            f"{args.missing_type}_r{format(float(args.missing_ratio), 'g')}"
        )
    elif args.source_type == "natural_missing":
        model_id = f"{args.base_dataset}_{args.seq_len}_{args.pred_len}_natural"
    else:
        model_id = f"{args.base_dataset}_{args.seq_len}_{args.pred_len}_clean"
    command = [
        sys.executable,
        str(run_script),
        "--is_training",
        "1",
        "--seed",
        str(cfg["seed"]),
        "--root_path",
        str(csv_path.parent) + "/",
        "--data_path",
        csv_path.name,
        "--checkpoints",
        str(run_checkpoint_root),
        "--model_id",
        model_id,
        "--model",
        str(defaults["model"]),
        "--data",
        str(defaults["data"]),
        "--features",
        str(defaults["features"]),
        "--seq_len",
        str(args.seq_len),
        "--pred_len",
        str(args.pred_len),
        "--enc_in",
        str(channels),
        "--dec_in",
        str(channels),
        "--c_out",
        str(channels),
        "--d_model",
        str(defaults["d_model"]),
        "--e_layers",
        str(defaults["e_layers"]),
        "--d_ff",
        str(defaults["d_ff"]),
        "--n_heads",
        str(defaults["n_heads"]),
        "--dropout",
        str(defaults["dropout"]),
        "--en_conv_hidden_size",
        str(defaults["en_conv_hidden_size"]),
        "--per_mem_size",
        str(defaults["per_mem_size"]),
        "--topK",
        str(defaults["topK"]),
        "--thres1",
        str(defaults["thres1"]),
        "--thres2",
        str(defaults["thres2"]),
        "--M",
        str(defaults["M"]),
        "--memory_size",
        str(defaults["memory_size"]),
        "--momentum",
        str(defaults["momentum"]),
        "--short_len",
        str(defaults["short_len"]),
        "--num_pattn",
        str(defaults["num_pattn"]),
        "--num_dG",
        str(defaults["num_dG"]),
        "--encoder_type",
        str(defaults["encoder_type"]),
        "--memnet",
        str(defaults["memnet"]),
        "--mem_type",
        str(defaults["mem_type"]),
        "--mean_type",
        str(defaults["mean_type"]),
        "--fillna",
        str(defaults["fillna"]),
        "--loss",
        str(defaults["loss"]),
        "--lradj",
        str(defaults["lradj"]),
        "--train_epochs",
        str(training_cfg["train_epochs"]),
        "--batch_size",
        str(batch_size),
        "--learning_rate",
        str(training_cfg["learning_rate"]),
        "--patience",
        str(training_cfg["patience"]),
        "--itr",
        str(training_cfg["itr"]),
        "--gpu",
        str(args.gpu),
        "--mask",
    ]

    print("===== S4M Training Command =====")
    print(" ".join(command))
    if args.dry_run:
        print("Dry-run enabled, exiting.")
        return 0

    if not run_script.is_file():
        raise FileNotFoundError(f"S4M run script not found: {run_script}")
    before = {
        path: path.stat().st_mtime_ns
        for path in run_checkpoint_root.rglob("checkpoint.pth")
    }
    # Official S4M imports `from S4...` via model/; wandb.init requires a mode even offline.
    env = os.environ.copy()
    py_paths = [
        str(s4m_repo),
        str(s4m_repo / "model"),
        env.get("PYTHONPATH", ""),
    ]
    env["PYTHONPATH"] = os.pathsep.join(p for p in py_paths if p)
    env.setdefault("WANDB_MODE", "offline")
    env.setdefault("WANDB_DISABLED", "true")
    completed = subprocess.run(command, cwd=str(s4m_repo), check=False, env=env)
    if completed.returncode != 0:
        raise RuntimeError(
            f"S4M official training failed with exit_code={completed.returncode} "
            f"model_id={model_id} dataset={args.base_dataset} "
            f"missing_type={args.missing_type if args.source_type == 'preprocess_missing' else 'none'} "
            f"csv={csv_path}"
        )
    produced = [
        path
        for path in run_checkpoint_root.rglob("checkpoint.pth")
        if path not in before or path.stat().st_mtime_ns > before[path]
    ]
    if len(produced) != 1:
        raise RuntimeError(
            f"Expected one new S4M checkpoint, found {len(produced)} under "
            f"{run_checkpoint_root} for model_id={model_id}. "
            "Official training may have crashed before saving weights."
        )
    destination = checkpoint_path(
        REPO_ROOT / "checkpoints" / "forecasting",
        model_id="s4m",
        base_dataset=args.base_dataset,
        lookback=args.seq_len,
        horizon=args.pred_len,
        seed=int(cfg["seed"]),
        imputation_method=(
            "without_imputation" if args.source_type == "preprocess_missing" else None
        ),
        missing_ratio=(args.missing_ratio if args.source_type == "preprocess_missing" else None),
        missing_type=(args.missing_type if args.source_type == "preprocess_missing" else None),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_destination = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(produced[0], tmp_destination)
    tmp_destination.replace(destination)
    meta_path = destination.with_suffix(".json")
    meta_tmp = meta_path.with_suffix(".json.tmp")
    meta_tmp.write_text(
        json.dumps(
            {
                "model_id": "s4m",
                "base_dataset": args.base_dataset,
                "lookback": args.seq_len,
                "horizon": args.pred_len,
                "seed": int(cfg["seed"]),
                "source_type": args.source_type,
                "missing_type": args.missing_type if args.source_type == "preprocess_missing" else "",
                "missing_ratio": args.missing_ratio if args.source_type == "preprocess_missing" else "",
                "imputation_method": (
                    "without_imputation" if args.source_type == "preprocess_missing" else ""
                ),
                "source_checkpoint": str(produced[0]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    meta_tmp.replace(meta_path)
    update_checkpoint_manifest(
        REPO_ROOT / "checkpoints" / "forecasting_manifest.csv",
        model_id="s4m",
        base_dataset=args.base_dataset,
        lookback=args.seq_len,
        horizon=args.pred_len,
        seed=int(cfg["seed"]),
        path=destination,
        imputation_method=(
            "without_imputation" if args.source_type == "preprocess_missing" else None
        ),
        missing_ratio=(args.missing_ratio if args.source_type == "preprocess_missing" else None),
        missing_type=(args.missing_type if args.source_type == "preprocess_missing" else None),
    )
    print(f"registered_checkpoint: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
