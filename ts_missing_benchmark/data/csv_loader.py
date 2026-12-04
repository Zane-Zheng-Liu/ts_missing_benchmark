from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from ts_missing_benchmark.data.dataset import BenchmarkDataset, DatasetSchema


def _read_csv(csv_path: str | Path) -> tuple[Path, pd.DataFrame]:
    resolved_path = Path(csv_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"CSV file not found: {resolved_path}")

    df = pd.read_csv(resolved_path)
    df.columns = df.columns.astype(str).str.strip()
    return resolved_path, df


def _validate_required_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def _parse_timestamp_column(df: pd.DataFrame, time_col: str, *, context: str) -> pd.Series:
    raw_timestamps = df[time_col]
    parsed_timestamps = pd.to_datetime(raw_timestamps, errors="coerce")

    invalid_mask = parsed_timestamps.isna() & raw_timestamps.notna()
    if invalid_mask.any():
        invalid_examples = raw_timestamps[invalid_mask].astype(str).head(5).tolist()
        raise ValueError(
            f"Failed to parse timestamps in column {time_col!r} for {context}. "
            f"Examples: {invalid_examples}"
        )

    if parsed_timestamps.isna().any():
        raise ValueError(f"Timestamp column {time_col!r} contains missing values for {context}.")

    return parsed_timestamps


def _normalize_feature_name_series(series: pd.Series, *, column_name: str) -> pd.Series:
    normalized = series.astype("string").str.strip()
    empty_mask = normalized.isna() | normalized.eq("")
    if empty_mask.any():
        raise ValueError(
            f"Feature name column {column_name!r} contains empty values at rows "
            f"{(series.index[empty_mask][:5] + 1).tolist()}."
        )
    return normalized


def _validate_feature_names(feature_names: list[str]) -> None:
    if not feature_names:
        raise ValueError("No feature columns were found after normalization.")

    normalized_feature_names = [str(feature).strip() for feature in feature_names]
    empty_names = [feature for feature in normalized_feature_names if feature == ""]
    if empty_names:
        raise ValueError("Feature names must be non-empty strings.")

    if len(set(normalized_feature_names)) != len(normalized_feature_names):
        duplicates = sorted(
            {
                feature
                for feature in normalized_feature_names
                if normalized_feature_names.count(feature) > 1
            }
        )
        raise ValueError(f"Feature names must be unique after stripping whitespace: {duplicates}")


def _coerce_numeric_column(df: pd.DataFrame, column_name: str) -> pd.Series:
    source = df[column_name]
    # NOTE:
    # `Series.str.*` over nullable strings may produce NA booleans. If we pass that
    # mask directly into `Series.mask`, NA in mask can accidentally propagate and
    # blank out valid numeric rows. We explicitly coerce NA booleans to False first.
    empty_mask = source.astype("string").str.strip().eq("").fillna(False)
    cleaned = source.mask(empty_mask, pd.NA)
    numeric = pd.to_numeric(cleaned, errors="coerce")

    invalid_mask = numeric.isna() & cleaned.notna()
    if invalid_mask.any():
        invalid_examples = cleaned[invalid_mask].astype(str).head(5).tolist()
        raise ValueError(
            f"Column {column_name!r} contains non-numeric values that cannot be converted. "
            f"Examples: {invalid_examples}"
        )

    return numeric.astype(float)


def _is_numeric_feature_column(df: pd.DataFrame, column_name: str) -> bool:
    source = df[column_name]
    empty_mask = source.astype("string").str.strip().eq("").fillna(False)
    cleaned = source.mask(empty_mask, pd.NA)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    invalid_mask = numeric.isna() & cleaned.notna()
    return not bool(invalid_mask.any())


def _resolve_wide_feature_columns(
    df: pd.DataFrame,
    *,
    time_col: str,
    feature_columns: list[str] | None,
) -> list[str]:
    if feature_columns is not None:
        return feature_columns
    candidates = [column for column in df.columns if column != time_col]
    numeric_columns = [
        column for column in candidates if _is_numeric_feature_column(df, column)
    ]
    if not numeric_columns:
        raise ValueError(
            f"No numeric feature columns found after excluding {time_col!r}. "
            f"Available columns: {list(df.columns)}"
        )
    return numeric_columns


def _finalize_dataset(
    *,
    source_path: Path,
    schema: DatasetSchema,
    time_col: str,
    raw_frame: pd.DataFrame,
    normalized_frame: pd.DataFrame,
    feature_metadata: pd.DataFrame | None = None,
) -> BenchmarkDataset:
    feature_names = normalized_frame.columns.tolist()
    _validate_feature_names(feature_names)

    timestamps = pd.DatetimeIndex(normalized_frame.index, name=time_col)
    values = normalized_frame.to_numpy(dtype=float, copy=True)
    original_missing_mask = normalized_frame.isna().to_numpy(dtype=bool, copy=True)
    benchmark_injected_missing_mask = np.zeros_like(original_missing_mask, dtype=bool)

    metadata_columns: tuple[str, ...] = ()
    if feature_metadata is not None and not feature_metadata.empty:
        metadata_columns = tuple(
            column for column in feature_metadata.columns.tolist() if column != "feature_name"
        )

    return BenchmarkDataset(
        source_path=source_path,
        schema=schema,
        time_col=time_col,
        feature_names=tuple(feature_names),
        timestamps=timestamps,
        values=values,
        original_missing_mask=original_missing_mask,
        benchmark_injected_missing_mask=benchmark_injected_missing_mask,
        frame=normalized_frame.copy(),
        raw_frame=raw_frame.copy(),
        feature_metadata=feature_metadata.copy() if feature_metadata is not None else None,
        metadata_columns=metadata_columns,
    )


def _normalize_wide_dataset_without_time(
    *,
    source_path: Path,
    df: pd.DataFrame,
    time_col: str,
    feature_columns: list[str] | None,
) -> BenchmarkDataset:
    resolved_time_col = time_col or "index"
    feature_columns = _resolve_wide_feature_columns(
        df, time_col=resolved_time_col, feature_columns=feature_columns
    )
    _validate_required_columns(df, feature_columns)
    _validate_feature_names(feature_columns)
    numeric_columns = {
        column: _coerce_numeric_column(df, column).to_numpy(dtype=float, copy=False)
        for column in feature_columns
    }
    timestamps = pd.date_range("1970-01-01", periods=len(df), freq="s")
    normalized_frame = pd.DataFrame(
        numeric_columns,
        index=pd.DatetimeIndex(timestamps),
    )
    normalized_frame.index.name = resolved_time_col
    raw_frame = df.reset_index(drop=True).copy()
    raw_frame[resolved_time_col] = timestamps
    return _finalize_dataset(
        source_path=source_path,
        schema="wide",
        time_col=resolved_time_col,
        raw_frame=raw_frame,
        normalized_frame=normalized_frame,
    )


def _normalize_wide_dataset(
    *,
    source_path: Path,
    df: pd.DataFrame,
    time_col: str,
    feature_columns: list[str] | None,
) -> BenchmarkDataset:
    if not time_col or time_col not in df.columns:
        return _normalize_wide_dataset_without_time(
            source_path=source_path,
            df=df,
            time_col=time_col,
            feature_columns=feature_columns,
        )
    _validate_required_columns(df, [time_col])

    feature_columns = _resolve_wide_feature_columns(
        df, time_col=time_col, feature_columns=feature_columns
    )
    _validate_required_columns(df, feature_columns)
    _validate_feature_names(feature_columns)

    parsed_timestamps = _parse_timestamp_column(df, time_col, context=f"wide dataset {source_path}")
    sort_order = parsed_timestamps.sort_values(kind="stable").index
    sorted_df = df.loc[sort_order].reset_index(drop=True).copy()
    sorted_timestamps = parsed_timestamps.loc[sort_order].reset_index(drop=True)

    duplicated_timestamps = sorted_timestamps.duplicated()
    if duplicated_timestamps.any():
        duplicate_examples = sorted_timestamps[duplicated_timestamps].astype(str).head(5).tolist()
        raise ValueError(
            f"Wide dataset {source_path} contains duplicated timestamps. Examples: {duplicate_examples}"
        )

    # Build from raw arrays (not aligned Series) to avoid index-alignment NaN fill.
    numeric_columns = {
        column: _coerce_numeric_column(sorted_df, column).to_numpy(dtype=float, copy=False)
        for column in feature_columns
    }
    normalized_frame = pd.DataFrame(
        numeric_columns,
        index=pd.DatetimeIndex(sorted_timestamps),
    )
    normalized_frame.index.name = time_col

    sorted_df[time_col] = pd.DatetimeIndex(sorted_timestamps)
    return _finalize_dataset(
        source_path=source_path,
        schema="wide",
        time_col=time_col,
        raw_frame=sorted_df,
        normalized_frame=normalized_frame,
    )


def _build_feature_metadata(
    *,
    sorted_df: pd.DataFrame,
    series_id_col: str,
    metadata_columns: list[str],
    feature_order: list[str],
) -> pd.DataFrame | None:
    if not metadata_columns:
        return None

    deduplicated_rows = (
        sorted_df[[series_id_col, *metadata_columns]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    for metadata_col in metadata_columns:
        per_feature_unique = (
            deduplicated_rows.groupby(series_id_col, dropna=False)[metadata_col]
            .nunique(dropna=True)
        )
        inconsistent_features = per_feature_unique[per_feature_unique > 1]
        if not inconsistent_features.empty:
            raise ValueError(
                f"Metadata column {metadata_col!r} has inconsistent values for features "
                f"{inconsistent_features.index.astype(str).tolist()}."
            )

    metadata = (
        deduplicated_rows.groupby(series_id_col, dropna=False, sort=False)[metadata_columns]
        .first()
        .reset_index()
        .rename(columns={series_id_col: "feature_name"})
    )
    metadata["feature_name"] = metadata["feature_name"].astype(str)
    metadata["feature_name"] = pd.Categorical(
        metadata["feature_name"],
        categories=feature_order,
        ordered=True,
    )
    metadata = metadata.sort_values("feature_name").reset_index(drop=True)
    metadata["feature_name"] = metadata["feature_name"].astype(str)
    return metadata


def _normalize_long_dataset(
    *,
    source_path: Path,
    df: pd.DataFrame,
    time_col: str,
    value_col: str,
    series_id_col: str,
    metadata_columns: list[str] | None,
) -> BenchmarkDataset:
    _validate_required_columns(df, [time_col, value_col, series_id_col])

    extra_columns = [
        column for column in df.columns if column not in {time_col, value_col, series_id_col}
    ]
    metadata_columns = extra_columns if metadata_columns is None else metadata_columns
    _validate_required_columns(df, metadata_columns)

    parsed_timestamps = _parse_timestamp_column(df, time_col, context=f"long dataset {source_path}")
    normalized_feature_ids = _normalize_feature_name_series(df[series_id_col], column_name=series_id_col)
    numeric_values = _coerce_numeric_column(df, value_col)

    working_df = df.copy()
    working_df[time_col] = pd.DatetimeIndex(parsed_timestamps)
    working_df[series_id_col] = normalized_feature_ids.astype(str)
    working_df[value_col] = numeric_values
    working_df = working_df.sort_values(by=[time_col], kind="stable").reset_index(drop=True)

    duplicate_pairs = working_df.duplicated(subset=[time_col, series_id_col], keep=False)
    if duplicate_pairs.any():
        duplicate_examples = (
            working_df.loc[duplicate_pairs, [time_col, series_id_col]]
            .astype(str)
            .drop_duplicates()
            .head(5)
            .to_dict(orient="records")
        )
        raise ValueError(
            f"Long dataset {source_path} cannot be pivoted because duplicate "
            f"(timestamp, feature) pairs were found. Examples: {duplicate_examples}"
        )

    feature_order = pd.Index(pd.unique(working_df[series_id_col])).astype(str).tolist()
    _validate_feature_names(feature_order)

    normalized_frame = working_df.pivot(
        index=time_col,
        columns=series_id_col,
        values=value_col,
    )
    normalized_frame = normalized_frame.reindex(columns=feature_order)
    normalized_frame = normalized_frame.sort_index(kind="stable")
    normalized_frame.index.name = time_col
    normalized_frame.columns.name = None

    feature_metadata = _build_feature_metadata(
        sorted_df=working_df,
        series_id_col=series_id_col,
        metadata_columns=metadata_columns,
        feature_order=feature_order,
    )

    return _finalize_dataset(
        source_path=source_path,
        schema="long",
        time_col=time_col,
        raw_frame=working_df,
        normalized_frame=normalized_frame,
        feature_metadata=feature_metadata,
    )


def load_benchmark_csv(
    csv_path: str | Path,
    *,
    schema: DatasetSchema | None = None,
    time_col: str = "date",
    value_col: str = "data",
    series_id_col: str = "cols",
    feature_columns: list[str] | None = None,
    metadata_columns: list[str] | None = None,
) -> BenchmarkDataset:
    """
    Load a raw CSV and normalize it into a unified benchmark-ready dataset object.

    Supported schemas:
    - wide: one timestamp column plus one or more numeric feature columns
    - long: one timestamp column, one numeric value column, and one feature-id column

    For long datasets, any extra columns are preserved as per-feature metadata when
    they are consistent within each feature.
    """
    source_path, df = _read_csv(csv_path)

    if schema is None:
        if value_col in df.columns and series_id_col in df.columns:
            schema = "long"
        elif time_col in df.columns:
            schema = "wide"
        else:
            raise ValueError(
                "Unable to infer dataset schema. Provide `schema=\"wide\"` or "
                f"`schema=\"long\"`. Available columns: {df.columns.tolist()}"
            )

    if schema == "wide":
        return _normalize_wide_dataset(
            source_path=source_path,
            df=df,
            time_col=time_col,
            feature_columns=feature_columns,
        )

    if schema == "long":
        return _normalize_long_dataset(
            source_path=source_path,
            df=df,
            time_col=time_col,
            value_col=value_col,
            series_id_col=series_id_col,
            metadata_columns=metadata_columns,
        )

    raise ValueError(f"Unsupported dataset schema: {schema}")


def load_univariate_csv(
    csv_path: str | Path,
    target_col: str,
    time_col: str = "date",
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Backward-compatible wide-format univariate loader.
    """
    dataset = load_benchmark_csv(
        csv_path,
        schema="wide",
        time_col=time_col,
        feature_columns=[target_col],
    )
    normalized_df = dataset.to_dataframe(include_time=True)
    series = dataset.values.copy()
    return normalized_df, series


def load_long_univariate_csv(
    csv_path: str | Path,
    time_col: str,
    value_col: str,
    series_id_col: str,
    series_id_value: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Backward-compatible long-format univariate loader.
    """
    dataset = load_benchmark_csv(
        csv_path,
        schema="long",
        time_col=time_col,
        value_col=value_col,
        series_id_col=series_id_col,
    )
    selected_feature = str(series_id_value).strip()
    filtered_dataset = dataset.select_features([selected_feature])
    filtered_df = filtered_dataset.raw_frame[
        filtered_dataset.raw_frame[series_id_col].astype(str).str.strip() == selected_feature
    ].copy()

    if filtered_df.empty:
        raise ValueError(
            f"No rows found for {series_id_col} == {series_id_value}. "
            f"Available values: {list(dataset.feature_names[:20])}"
        )

    filtered_df = filtered_df.sort_values(by=time_col, kind="stable").reset_index(drop=True)
    series = filtered_dataset.values.copy()
    return filtered_df, series


def load_multivariate_csv(
    csv_path: str | Path,
    time_col: str = "date",
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """
    Backward-compatible wide-format multivariate loader.
    """
    dataset = load_benchmark_csv(
        csv_path,
        schema="wide",
        time_col=time_col,
    )
    normalized_df = dataset.to_dataframe(include_time=True)
    data = dataset.values.copy()
    return normalized_df, data, list(dataset.feature_names)