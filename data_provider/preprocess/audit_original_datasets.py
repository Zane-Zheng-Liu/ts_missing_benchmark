"""Audit datasets under ``dataset/forecasting/original/`` for two properties:

1. **Time-step regularity**: do consecutive timestamps follow a uniform stride?
   We report the modal stride and any deviations.
2. **Missing values**: how many empty cells exist in numeric columns?

For panel-style datasets (PhysioNet 2012, PhysioNet 2019, Human_Activity)
the time axis is NOT a single global timeline; we report per-entity
regularity instead.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ORIGINAL_DIR = Path("dataset/forecasting/original")


def fmt_td(value: float | pd.Timedelta) -> str:
    if isinstance(value, pd.Timedelta):
        td = value
    else:
        td = pd.Timedelta(value, unit="ns")
    total_seconds = td.total_seconds()
    if total_seconds == 0:
        return "0s"
    if total_seconds % 86400 == 0:
        return f"{int(total_seconds // 86400)}d"
    if total_seconds % 3600 == 0:
        return f"{int(total_seconds // 3600)}h"
    if total_seconds % 60 == 0:
        return f"{int(total_seconds // 60)}min"
    return f"{total_seconds:.3f}s"


def analyze_time_axis(timestamps: pd.Series) -> dict:
    """Analyze a sorted, deduplicated DatetimeIndex for stride regularity."""
    ts = pd.to_datetime(timestamps, errors="coerce")
    n_invalid = int(ts.isna().sum())
    ts = ts.dropna().sort_values().reset_index(drop=True)
    n_dup = int(ts.duplicated().sum())
    ts = ts.drop_duplicates()

    if len(ts) < 2:
        return {
            "n_timestamps": len(ts),
            "n_invalid_dates": n_invalid,
            "n_duplicate_dates": n_dup,
            "modal_stride": None,
            "irregular_pairs": 0,
            "irregular_pct": 0.0,
            "stride_examples": [],
        }

    deltas = ts.diff().dropna()
    counts = deltas.value_counts()
    modal_stride: pd.Timedelta = counts.index[0]
    irregular = deltas[deltas != modal_stride]

    n_pairs = len(deltas)
    n_irregular = len(irregular)

    examples: list[tuple[str, str, int]] = []
    if n_irregular > 0:
        irregular_counts = irregular.value_counts().head(5)
        for stride_val, cnt in irregular_counts.items():
            examples.append(
                (fmt_td(stride_val), str(stride_val), int(cnt))
            )

    return {
        "n_timestamps": len(ts),
        "n_invalid_dates": n_invalid,
        "n_duplicate_dates": n_dup,
        "modal_stride": fmt_td(modal_stride),
        "modal_stride_count": int(counts.iloc[0]),
        "irregular_pairs": n_irregular,
        "irregular_pct": (n_irregular / n_pairs * 100.0) if n_pairs else 0.0,
        "n_pairs": n_pairs,
        "stride_examples": examples,
        "total_unique_strides": int(deltas.nunique()),
    }


def analyze_dataset(path: Path) -> dict:
    """Decide which schema each dataset follows, then run the right audit."""
    name = path.stem
    info: dict = {"name": name, "path": str(path)}

    df = pd.read_csv(path, low_memory=False)
    info["rows"] = len(df)
    info["cols"] = df.shape[1]

    # ---- compute missing-value stats over numeric / value columns ----
    schema_kind = "global_long"  # default
    metadata_cols: list[str] = []

    if {"RecordID", "hour"}.issubset(df.columns):
        schema_kind = "panel_physionet2012"
        metadata_cols = [
            "RecordID", "hour",
            "In_hospital_death", "SAPS_I", "SOFA",
            "Length_of_stay", "Survival",
        ]
    elif {"RecordID", "ICULOS", "hospital"}.issubset(df.columns):
        schema_kind = "panel_physionet2019"
        metadata_cols = ["RecordID", "hospital", "ICULOS", "SepsisLabel"]
    elif {"date", "sequence", "activity"}.issubset(df.columns):
        schema_kind = "panel_human_activity"
        metadata_cols = ["date", "sequence", "activity"]
    elif "date" in df.columns:
        schema_kind = "global_long"
        metadata_cols = ["date"]
    else:
        schema_kind = "unknown"

    info["schema"] = schema_kind

    value_cols = [c for c in df.columns if c not in metadata_cols]
    numeric_value_cols = [
        c for c in value_cols if pd.api.types.is_numeric_dtype(df[c])
    ]
    info["numeric_value_cols"] = len(numeric_value_cols)
    if numeric_value_cols:
        nan_total = int(df[numeric_value_cols].isna().sum().sum())
        nan_density = nan_total / (len(df) * len(numeric_value_cols))
        info["nan_cells"] = nan_total
        info["nan_density"] = nan_density
        info["fully_nan_cols"] = int(
            (df[numeric_value_cols].notna().sum() == 0).sum()
        )
    else:
        info["nan_cells"] = 0
        info["nan_density"] = 0.0
        info["fully_nan_cols"] = 0

    # ---- analyze time axis ----
    if schema_kind == "global_long":
        # In `original/`, all of these are stored long-form (date, data, cols)
        # so we analyze unique timestamps.
        info["time_axis"] = analyze_time_axis(df["date"].drop_duplicates())
        info["entities"] = None
    elif schema_kind == "panel_human_activity":
        # Date is per-row at ms resolution but irregular by construction.
        info["time_axis"] = analyze_time_axis(df["date"].drop_duplicates())
        info["entities"] = {
            "key": "sequence",
            "n_entities": int(df["sequence"].nunique()),
        }
    elif schema_kind == "panel_physionet2012":
        # `hour` is integer 0..47 per patient; check per-patient regularity.
        per_patient_strides = (
            df.sort_values(["RecordID", "hour"])
              .groupby("RecordID")["hour"]
              .apply(lambda s: tuple(np.diff(s.values).tolist()))
        )
        all_strides = Counter()
        for strides in per_patient_strides:
            all_strides.update(strides)
        modal_stride = all_strides.most_common(1)[0][0] if all_strides else None
        irregular = sum(c for s, c in all_strides.items() if s != modal_stride)
        total_pairs = sum(all_strides.values())
        info["time_axis"] = {
            "kind": "per_patient",
            "modal_stride": f"{modal_stride}h" if modal_stride is not None else None,
            "modal_stride_count": int(all_strides.get(modal_stride, 0)),
            "n_pairs": total_pairs,
            "irregular_pairs": irregular,
            "irregular_pct": (irregular / total_pairs * 100.0) if total_pairs else 0.0,
            "stride_examples": [
                (f"{s}h", str(s), c)
                for s, c in all_strides.most_common(6)
                if s != modal_stride
            ][:5],
            "total_unique_strides": len(all_strides),
        }
        info["entities"] = {
            "key": "RecordID",
            "n_entities": int(df["RecordID"].nunique()),
        }
    elif schema_kind == "panel_physionet2019":
        per_patient_strides = (
            df.sort_values(["RecordID", "ICULOS"])
              .groupby("RecordID")["ICULOS"]
              .apply(lambda s: tuple(np.diff(s.values).tolist()))
        )
        all_strides = Counter()
        for strides in per_patient_strides:
            all_strides.update(strides)
        modal_stride = all_strides.most_common(1)[0][0] if all_strides else None
        irregular = sum(c for s, c in all_strides.items() if s != modal_stride)
        total_pairs = sum(all_strides.values())
        info["time_axis"] = {
            "kind": "per_patient",
            "modal_stride": f"{modal_stride}h" if modal_stride is not None else None,
            "modal_stride_count": int(all_strides.get(modal_stride, 0)),
            "n_pairs": total_pairs,
            "irregular_pairs": irregular,
            "irregular_pct": (irregular / total_pairs * 100.0) if total_pairs else 0.0,
            "stride_examples": [
                (f"{s}h", str(s), c)
                for s, c in all_strides.most_common(6)
                if s != modal_stride
            ][:5],
            "total_unique_strides": len(all_strides),
        }
        info["entities"] = {
            "key": "RecordID",
            "n_entities": int(df["RecordID"].nunique()),
        }
    else:
        info["time_axis"] = None
        info["entities"] = None

    return info


def print_report(infos: list[dict]) -> None:
    print("=" * 110)
    print(f"{'DATASET':<22} {'ROWS':>10} {'COLS':>5} {'NUM-COLS':>9} "
          f"{'NaN%':>7} {'STRIDE':>8} {'IRREG%':>8} {'#STRIDES':>9}  NOTES")
    print("-" * 110)
    for info in infos:
        ta = info.get("time_axis") or {}
        nan_density_pct = info["nan_density"] * 100.0
        irregular_pct = ta.get("irregular_pct", 0.0)
        modal = ta.get("modal_stride") or "n/a"
        n_strides = ta.get("total_unique_strides", 0)
        notes = []
        if info["fully_nan_cols"]:
            notes.append(f"{info['fully_nan_cols']} all-NaN cols")
        if info.get("entities"):
            notes.append(f"panel: {info['entities']['n_entities']} entities")
        notes_str = "; ".join(notes)
        print(
            f"{info['name']:<22} {info['rows']:>10,} {info['cols']:>5} "
            f"{info['numeric_value_cols']:>9} "
            f"{nan_density_pct:>6.2f}% {modal:>8} "
            f"{irregular_pct:>7.2f}% {n_strides:>9}  {notes_str}"
        )
    print("=" * 110)
    print()
    print("Per-dataset stride breakdown (showing up to 5 most-common irregular strides):")
    print("-" * 110)
    for info in infos:
        ta = info.get("time_axis") or {}
        if not ta.get("stride_examples"):
            continue
        print(f"\n[{info['name']}]  modal stride = {ta['modal_stride']} "
              f"({ta['modal_stride_count']:,} of {ta['n_pairs']:,} pairs); "
              f"{ta['irregular_pairs']:,} irregular pairs:")
        for s_pretty, _s_raw, cnt in ta["stride_examples"]:
            print(f"    stride {s_pretty:<10}  {cnt:>10,} occurrences")


def main() -> int:
    files = sorted(ORIGINAL_DIR.glob("*.csv"))
    if not files:
        print(f"No CSVs found under {ORIGINAL_DIR}", file=sys.stderr)
        return 1
    infos = []
    for fp in files:
        print(f"... auditing {fp.name}", flush=True)
        infos.append(analyze_dataset(fp))
    print()
    print_report(infos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
