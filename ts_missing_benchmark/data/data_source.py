"""Unified local data entry for benchmark experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from ts_missing_benchmark.data.csv_loader import load_benchmark_csv
from ts_missing_benchmark.data.dataset import BenchmarkDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
FORECASTING_DIR = REPO_ROOT / "dataset" / "forecasting"
METADATA_PATH = FORECASTING_DIR / "METADATA.csv"
REGISTRY_PATH = FORECASTING_DIR / "DATA_REGISTRY.csv"

_IMPUTER_ALIASES: dict[str, str] = {
    "zero": "zero_imputation",
    "mean": "Mean_imputation",
    "linear": "Linear_imputation",
    "forward_fill": "Ffill_imputation",
    "ffill": "Ffill_imputation",
    "knn": "KNN_imputation",
    "mice": "MICE_imputation",
    "mf": "MF_imputation",
    "matrix_factorization": "MF_imputation",
    "brits": "BRITS_imputation",
    "saits": "SAITS_imputation",
    "csdi": "CSDI_imputation",
    "gp-vae": "GP-VAE_imputation",
    "gp_vae": "GP-VAE_imputation",
    "rgain": "rGAIN_imputation",
    "without": "without_imputation",
    "without_imputation": "without_imputation",
}


def _normalize_base_name(name: str) -> str:
    text = str(name).strip()
    if text.lower().endswith(".csv"):
        return text[:-4]
    return text


def _normalize_file_name(name: str) -> str:
    text = str(name).strip()
    return text if text.lower().endswith(".csv") else f"{text}.csv"


def _normalize_imputer(name: str | None) -> str:
    if name is None:
        return ""
    text = str(name).strip()
    if not text:
        return ""
    lowered = text.lower()
    if lowered in _IMPUTER_ALIASES:
        return _IMPUTER_ALIASES[lowered]
    if lowered == "zero_imputation":
        return "zero_imputation"
    if text.endswith("_imputation"):
        return text
    return f"{text}_imputation" if lowered not in {"without"} else "without_imputation"


def _normalize_ratio(value: float | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none", "natural"}:
            return ""
    return format(float(value), "g")


@dataclass(frozen=True)
class VariantQuery:
    """Experiment variant selector for DATA_REGISTRY lookup."""

    base_dataset: str
    missing_type: str | None = None
    missing_ratio: float | str | None = None
    imputation_method: str | None = None
    source_type: str | None = None

    def normalized(self) -> VariantQuery:
        return VariantQuery(
            base_dataset=_normalize_base_name(self.base_dataset),
            missing_type=(self.missing_type or "").strip() or None,
            missing_ratio=self.missing_ratio,
            imputation_method=_normalize_imputer(self.imputation_method) or None,
            source_type=(self.source_type or "").strip() or None,
        )


@dataclass(frozen=True)
class ResolvedVariant:
    """A concrete CSV variant ready for loading."""

    base_dataset: str
    file_path: Path
    time_col: str
    source_type: str
    missing_type: str
    missing_ratio: str
    imputation_method: str
    metadata: Mapping[str, Any]

    @property
    def is_clean(self) -> bool:
        return not self.missing_type and not self.imputation_method

    @property
    def is_precomputed(self) -> bool:
        return self.source_type == "preprocess_missing"


class LocalDataSource:
  """
  Read datasets via METADATA.csv (base catalog) and DATA_REGISTRY.csv (file index).

  Experiments should use this class instead of reading CSV paths directly.
  """

  def __init__(
      self,
      *,
      repo_root: str | Path | None = None,
      metadata_path: str | Path | None = None,
      registry_path: str | Path | None = None,
  ) -> None:
      root = Path(repo_root) if repo_root is not None else REPO_ROOT
      self.repo_root = root.resolve()
      self.forecasting_dir = self.repo_root / "dataset" / "forecasting"
      self.metadata_path = (
          Path(metadata_path) if metadata_path is not None else self.forecasting_dir / "METADATA.csv"
      )
      self.registry_path = (
          Path(registry_path) if registry_path is not None else self.forecasting_dir / "DATA_REGISTRY.csv"
      )
      self._metadata = self._load_metadata()
      self._registry = self._load_registry()

  def _load_metadata(self) -> pd.DataFrame:
      if not self.metadata_path.is_file():
          raise FileNotFoundError(f"METADATA not found: {self.metadata_path}")
      metadata = pd.read_csv(self.metadata_path)
      if "file_name" not in metadata.columns:
          raise ValueError(f"METADATA must contain file_name column: {self.metadata_path}")
      metadata = metadata.copy()
      metadata["base_dataset"] = metadata["file_name"].map(_normalize_base_name)
      metadata = metadata.set_index("file_name", drop=False)
      return metadata

  def _load_registry(self) -> pd.DataFrame:
      if not self.registry_path.is_file():
          raise FileNotFoundError(
              f"DATA_REGISTRY not found: {self.registry_path}. "
              "Run: python build_existing_data_registry.py"
          )
      registry = pd.read_csv(self.registry_path)
      required = {"base_dataset", "file_path", "time_column"}
      missing = required - set(registry.columns)
      if missing:
          raise ValueError(f"DATA_REGISTRY missing columns {sorted(missing)}")
      registry = registry.copy()
      for column in ("missing_type", "missing_ratio", "imputation_method", "source_type"):
          if column not in registry.columns:
              registry[column] = ""
          registry[column] = registry[column].fillna("").astype(str)
      registry["missing_ratio"] = registry["missing_ratio"].map(
          lambda value: _normalize_ratio(value) if str(value).strip() else ""
      )
      registry["imputation_method"] = registry["imputation_method"].map(
          lambda value: _normalize_imputer(value) if str(value).strip() else ""
      )
      registry["file_path"] = registry["file_path"].astype(str)
      return registry

  def list_base_datasets(self) -> list[str]:
      return sorted(self._metadata["base_dataset"].unique().tolist())

  def get_metadata(self, base_dataset: str) -> pd.Series:
      file_name = _normalize_file_name(base_dataset)
      if file_name not in self._metadata.index:
          raise KeyError(
              f"Unknown base dataset {base_dataset!r}. "
              f"Available: {self.list_base_datasets()}"
          )
      return self._metadata.loc[file_name]

  def list_variants(
      self,
      base_dataset: str,
      *,
      missing_type: str | None = None,
      missing_ratio: float | str | None = None,
      imputation_method: str | None = None,
      source_type: str | None = None,
  ) -> pd.DataFrame:
      query = VariantQuery(
          base_dataset=base_dataset,
          missing_type=missing_type,
          missing_ratio=missing_ratio,
          imputation_method=imputation_method,
          source_type=source_type,
      ).normalized()
      mask = self._registry["base_dataset"].eq(query.base_dataset)
      if query.source_type:
          mask &= self._registry["source_type"].eq(query.source_type)
      if query.missing_type:
          mask &= self._registry["missing_type"].eq(query.missing_type)
      if query.missing_ratio is not None and str(query.missing_ratio).strip():
          mask &= self._registry["missing_ratio"].eq(_normalize_ratio(query.missing_ratio))
      if query.imputation_method:
          mask &= self._registry["imputation_method"].eq(query.imputation_method)
      return self._registry.loc[mask].reset_index(drop=True)

  def resolve(self, query: VariantQuery | Mapping[str, Any]) -> ResolvedVariant:
      if not isinstance(query, VariantQuery):
          query = VariantQuery(**dict(query))
      normalized = query.normalized()
      matches = self.list_variants(
          normalized.base_dataset,
          missing_type=normalized.missing_type,
          missing_ratio=normalized.missing_ratio,
          imputation_method=normalized.imputation_method,
          source_type=normalized.source_type,
      )
      if matches.empty:
          raise FileNotFoundError(self._format_not_found(normalized))
      if len(matches) > 1:
          preview = matches[["file_path", "source_type", "missing_type", "missing_ratio", "imputation_method"]]
          raise ValueError(
              f"Variant query is ambiguous for {normalized.base_dataset!r} "
              f"({len(matches)} matches). Refine missing_type/ratio/imputer/source_type.\n"
              f"{preview.head(5).to_string(index=False)}"
          )
      row = matches.iloc[0]
      file_path = (self.repo_root / row["file_path"]).resolve()
      if not file_path.is_file():
          raise FileNotFoundError(f"Registry points to missing file: {file_path}")
      return ResolvedVariant(
          base_dataset=normalized.base_dataset,
          file_path=file_path,
          time_col=str(row["time_column"]).strip() or "date",
          source_type=str(row["source_type"]),
          missing_type=str(row["missing_type"]),
          missing_ratio=str(row["missing_ratio"]),
          imputation_method=str(row["imputation_method"]),
          metadata=row.to_dict(),
      )

  def resolve_clean(self, base_dataset: str) -> ResolvedVariant:
      return self.resolve(
          VariantQuery(base_dataset=base_dataset, source_type="not_missing")
      )

  def resolve_natural(self, base_dataset: str) -> ResolvedVariant:
      return self.resolve(
          VariantQuery(base_dataset=base_dataset, source_type="natural_missing")
      )

  def load(
      self,
      query: VariantQuery | Mapping[str, Any],
      *,
      feature_columns: Sequence[str] | None = None,
  ) -> BenchmarkDataset:
      resolved = self.resolve(query)
      return self.load_resolved(resolved, feature_columns=feature_columns)

  def load_resolved(
      self,
      resolved: ResolvedVariant,
      *,
      feature_columns: Sequence[str] | None = None,
  ) -> BenchmarkDataset:
      dataset = load_benchmark_csv(
          resolved.file_path,
          schema="wide",
          time_col=resolved.time_col,
          feature_columns=list(feature_columns) if feature_columns is not None else None,
      )
      if feature_columns is None:
          return dataset
      return dataset.select_features(list(feature_columns))

  def load_series_list(
      self,
      queries: Sequence[VariantQuery | Mapping[str, Any]],
      *,
      feature_columns: Sequence[str] | None = None,
  ) -> list[BenchmarkDataset]:
      return [self.load(query, feature_columns=feature_columns) for query in queries]

  def _format_not_found(self, query: VariantQuery) -> str:
      available = self.list_variants(query.base_dataset)
      if available.empty:
          return f"No registry entries for base dataset {query.base_dataset!r}."
      hint = available[
          ["source_type", "missing_type", "missing_ratio", "imputation_method", "file_path"]
      ].head(8)
      return (
          f"No variant matched query: base={query.base_dataset!r}, "
          f"source_type={query.source_type!r}, missing_type={query.missing_type!r}, "
          f"missing_ratio={query.missing_ratio!r}, imputation_method={query.imputation_method!r}.\n"
          f"Available variants (first 8):\n{hint.to_string(index=False)}"
      )


def get_local_data_source(
    *,
    repo_root: str | Path | None = None,
    metadata_path: str | Path | None = None,
    registry_path: str | Path | None = None,
) -> LocalDataSource:
      return LocalDataSource(
          repo_root=repo_root,
          metadata_path=metadata_path,
          registry_path=registry_path,
      )
