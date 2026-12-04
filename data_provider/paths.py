"""Repository and dataset path constants (relative to repo root when run from there)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATASET_FORECASTING = REPO_ROOT / "dataset" / "forecasting"
METADATA_CSV = DATASET_FORECASTING / "METADATA.csv"
DATA_REGISTRY_CSV = DATASET_FORECASTING / "DATA_REGISTRY.csv"
ORIGINAL_DIR = DATASET_FORECASTING / "original"
NOT_MISSING_DIR = DATASET_FORECASTING / "not_missing"
ALIGNED_DIR = DATASET_FORECASTING / "aligned"
PREPROCESS_MISSING_DIR = DATASET_FORECASTING / "preprocess_missing"
WITHOUT_IMPUTATION_DIR = PREPROCESS_MISSING_DIR / "without_imputation"
