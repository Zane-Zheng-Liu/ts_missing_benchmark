from __future__ import annotations

from pathlib import Path

import pandas as pd

from ts_missing_benchmark.training.forecasting import (
    _normalize_imputation_key,
    _normalize_missing_ratio,
    _normalize_missing_type,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "checkpoints" / "forecasting_manifest.csv"


def resolve_checkpoint(
    *,
    model_id: str,
    base_dataset: str,
    lookback: int,
    horizon: int,
    seed: int,
    imputation_method: str | None = None,
    missing_ratio: float | str | None = None,
    missing_type: str | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Path | None:
    if not manifest_path.is_file():
        return None
    frame = pd.read_csv(manifest_path)
    required = {
        "model_id",
        "base_dataset",
        "lookback",
        "horizon",
        "seed",
        "checkpoint_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Checkpoint manifest missing columns: {sorted(missing)}")
    if "imputation_method" not in frame.columns:
        frame["imputation_method"] = ""
    if "missing_ratio" not in frame.columns:
        frame["missing_ratio"] = ""
    if "missing_type" not in frame.columns:
        frame["missing_type"] = ""
    frame["imputation_method"] = frame["imputation_method"].fillna("").astype(str)
    frame["missing_ratio"] = frame["missing_ratio"].fillna("").astype(str)
    frame["missing_type"] = frame["missing_type"].fillna("").astype(str)
    imputer = _normalize_imputation_key(imputation_method)
    ratio = _normalize_missing_ratio(missing_ratio)
    mtype = _normalize_missing_type(missing_type)

    def _match(ratio_tag: str, missing_type_tag: str) -> pd.DataFrame:
        return frame[
            frame["model_id"].astype(str).eq(model_id)
            & frame["base_dataset"].astype(str).eq(base_dataset)
            & frame["missing_type"].astype(str).eq(missing_type_tag)
            & frame["imputation_method"].astype(str).eq(imputer)
            & frame["missing_ratio"].astype(str).eq(ratio_tag)
            & frame["lookback"].astype(int).eq(int(lookback))
            & frame["horizon"].astype(int).eq(int(horizon))
            & frame["seed"].astype(int).eq(int(seed))
        ]

    # Prefer exact (missing_type, ratio), then legacy fall-backs used by EXP-1/EXP-5.
    candidates = [
        (ratio, mtype),
        (ratio, ""),
        ("", mtype),
        ("", ""),
    ]
    matches = pd.DataFrame()
    for ratio_tag, missing_type_tag in candidates:
        matches = _match(ratio_tag, missing_type_tag)
        if not matches.empty:
            break
    if matches.empty:
        return None
    if len(matches) > 1:
        raise ValueError(
            "Duplicate checkpoint manifest entries for "
            f"{model_id}/{base_dataset}/type={mtype or 'none'}/"
            f"imp={imputer or 'none'}/ratio={ratio or 'none'}/"
            f"lb{lookback}/h{horizon}/seed{seed}"
        )
    path = Path(str(matches.iloc[0]["checkpoint_path"]))
    return path if path.is_absolute() else REPO_ROOT / path
