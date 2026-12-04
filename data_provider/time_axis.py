"""Shared helpers for validating forecasting CSV time axes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def assert_unique_timestamps(
    df: pd.DataFrame,
    *,
    time_col: str = "date",
    source: str | Path | None = None,
) -> None:
    """Raise if ``time_col`` is missing, invalid, or contains duplicates."""
    label = str(source) if source is not None else "<dataframe>"
    if time_col not in df.columns:
        raise ValueError(f"{label}: missing {time_col!r} column")
    timestamps = pd.to_datetime(df[time_col], errors="coerce")
    n_invalid = int(timestamps.isna().sum())
    if n_invalid:
        raise ValueError(f"{label}: {n_invalid} invalid {time_col!r} values")
    n_dup = int(timestamps.duplicated().sum())
    if n_dup:
        examples = (
            timestamps[timestamps.duplicated(keep=False)]
            .astype(str)
            .value_counts()
            .head(5)
            .to_dict()
        )
        raise ValueError(
            f"{label}: {n_dup} duplicated {time_col!r} values. Examples: {examples}"
        )


def drop_duplicate_timestamps(
    df: pd.DataFrame,
    *,
    time_col: str = "date",
    keep: str = "first",
) -> tuple[pd.DataFrame, int]:
    """Drop duplicated timestamps and return ``(cleaned_df, n_removed)``."""
    if time_col not in df.columns:
        raise ValueError(f"missing {time_col!r} column")
    timestamps = pd.to_datetime(df[time_col], errors="coerce")
    mask = timestamps.notna() & ~timestamps.duplicated(keep=keep)
    cleaned = df.loc[mask].reset_index(drop=True)
    return cleaned, int(len(df) - len(cleaned))
