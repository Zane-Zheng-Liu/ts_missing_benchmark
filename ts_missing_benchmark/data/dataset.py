from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

DatasetSchema = Literal["wide", "long"]


@dataclass(frozen=True)
class BenchmarkDataset:
    """
    Unified internal dataset representation for benchmark pipelines.

    `values` keeps original missing values as `np.nan`.
    `original_missing_mask` marks missingness already present in the source data.
    `benchmark_injected_missing_mask` is reserved for masks added by the benchmark
    itself and is initialized to all-False during loading.
    """

    source_path: Path
    schema: DatasetSchema
    time_col: str
    feature_names: tuple[str, ...]
    timestamps: pd.DatetimeIndex
    values: np.ndarray
    original_missing_mask: np.ndarray
    benchmark_injected_missing_mask: np.ndarray
    frame: pd.DataFrame
    raw_frame: pd.DataFrame
    feature_metadata: pd.DataFrame | None = None
    metadata_columns: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        expected_shape = (len(self.timestamps), len(self.feature_names))
        if self.values.shape != expected_shape:
            raise ValueError(
                "values shape does not match timestamps/features: "
                f"{self.values.shape} vs {expected_shape}"
            )
        if self.original_missing_mask.shape != expected_shape:
            raise ValueError(
                "original_missing_mask shape does not match values: "
                f"{self.original_missing_mask.shape} vs {expected_shape}"
            )
        if self.benchmark_injected_missing_mask.shape != expected_shape:
            raise ValueError(
                "benchmark_injected_missing_mask shape does not match values: "
                f"{self.benchmark_injected_missing_mask.shape} vs {expected_shape}"
            )
        if tuple(self.frame.columns.tolist()) != self.feature_names:
            raise ValueError("frame columns must match feature_names in order.")

    @property
    def num_timesteps(self) -> int:
        return len(self.timestamps)

    @property
    def num_features(self) -> int:
        return len(self.feature_names)

    def to_dataframe(self, include_time: bool = True) -> pd.DataFrame:
        """
        Return a copy of the normalized wide matrix as a DataFrame.
        """
        df = self.frame.copy()
        if include_time:
            df.insert(0, self.time_col, self.timestamps)
        return df.reset_index(drop=True)

    def select_features(self, selected_features: Sequence[str]) -> "BenchmarkDataset":
        if not selected_features:
            raise ValueError("selected_features must contain at least one feature name.")

        normalized_selection = [str(feature).strip() for feature in selected_features]
        missing_features = [
            feature for feature in normalized_selection if feature not in self.feature_names
        ]
        if missing_features:
            raise ValueError(
                "Unknown feature names requested: "
                f"{missing_features}. Available features: {list(self.feature_names)}"
            )

        selected_columns = list(normalized_selection)
        selected_frame = self.frame[selected_columns].copy()
        selected_metadata = None
        if self.feature_metadata is not None and not self.feature_metadata.empty:
            selected_metadata = (
                self.feature_metadata[
                    self.feature_metadata["feature_name"].isin(selected_columns)
                ]
                .copy()
                .reset_index(drop=True)
            )

        return BenchmarkDataset(
            source_path=self.source_path,
            schema=self.schema,
            time_col=self.time_col,
            feature_names=tuple(selected_columns),
            timestamps=self.timestamps.copy(),
            values=selected_frame.to_numpy(dtype=float, copy=True),
            original_missing_mask=self.original_missing_mask[
                :, [self.feature_names.index(column) for column in selected_columns]
            ].copy(),
            benchmark_injected_missing_mask=self.benchmark_injected_missing_mask[
                :, [self.feature_names.index(column) for column in selected_columns]
            ].copy(),
            frame=selected_frame,
            raw_frame=self.raw_frame.copy(),
            feature_metadata=selected_metadata,
            metadata_columns=self.metadata_columns,
        )
