"""Offline data pipeline: preprocess, missing injection, batch imputation."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_FORECASTING = REPO_ROOT / "dataset" / "forecasting"
ORIGINAL_DIR = DATASET_FORECASTING / "original"
NOT_MISSING_DIR = DATASET_FORECASTING / "not_missing"
ALIGNED_DIR = DATASET_FORECASTING / "aligned"
PREPROCESS_MISSING_DIR = DATASET_FORECASTING / "preprocess_missing"
WITHOUT_IMPUTATION_DIR = PREPROCESS_MISSING_DIR / "without_imputation"

__all__ = [
    "REPO_ROOT",
    "DATASET_FORECASTING",
    "ORIGINAL_DIR",
    "NOT_MISSING_DIR",
    "ALIGNED_DIR",
    "PREPROCESS_MISSING_DIR",
    "WITHOUT_IMPUTATION_DIR",
]
