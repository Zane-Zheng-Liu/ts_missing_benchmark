"""Build a CSV registry of all usable dataset variants under dataset/forecasting/.

Read-only: does not create missing/imputed data or modify source files.

Run from repository root:
  python build_existing_data_registry.py
  python build_existing_data_registry.py --forecasting-dir dataset/forecasting

Writes dataset/forecasting/DATA_REGISTRY.csv (variant index; diagnostics go to outputs/).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_FORECASTING = REPO_ROOT / "dataset" / "forecasting"
DEFAULT_REGISTRY = REPO_ROOT / "dataset" / "forecasting" / "DATA_REGISTRY.csv"
DEFAULT_UNREADABLE = REPO_ROOT / "outputs" / "unreadable_files.csv"
DEFAULT_UNMAPPED = REPO_ROOT / "outputs" / "unmapped_files.csv"

TIME_COL_CANDIDATES = ("date", "time", "datetime", "timestamp")
RATIO_DIR_RE = re.compile(r"^ratio_(?P<ratio>[0-9]+(?:\.[0-9]+)?)$", re.IGNORECASE)
EXPERIMENT_GROUP_RE = re.compile(
    r"^(Main_Experimental_\d+|Sensitivity_Study(?:_\w+)?)$",
    re.IGNORECASE,
)

MISSING_TYPE_SEGMENTS = frozenset({
    "point_missing",
    "row_missing",
    "subsequence_missing",
    "Irregular_missing",
    "irregular_missing",
})

def detect_time_column(columns: list[str]) -> str:
    lower_map = {c.lower(): c for c in columns}
    for cand in TIME_COL_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    return ""


def value_columns_list(columns: list[str], time_col: str) -> str:
    """Semicolon-separated value column names (excluding time column)."""
    vals = [c for c in columns if c != time_col]
    return ";".join(vals)


def parse_preprocess_relative(rel: Path) -> dict[str, str]:
    """Extract imputation_method, missing_type, experiment_group, missing_ratio from path."""
    out: dict[str, str] = {
        "imputation_method": "",
        "missing_type": "",
        "experiment_group": "",
        "missing_ratio": "",
    }
    if not rel.parts:
        return out

    out["imputation_method"] = rel.parts[0]

    for part in rel.parts[1:-1]:
        pl = part.lower()
        if pl == "point_missing":
            out["missing_type"] = part
        elif pl == "row_missing":
            out["missing_type"] = part
        elif pl == "subsequence_missing":
            out["missing_type"] = part
        elif pl == "irregular_missing":
            out["missing_type"] = part

        m = RATIO_DIR_RE.match(part)
        if m:
            out["missing_ratio"] = m.group("ratio")
        if EXPERIMENT_GROUP_RE.match(part):
            out["experiment_group"] = part

    return out


def infer_base_dataset(file_name: str, missing_ratio: str) -> str:
    """Strip .csv and optional _<ratio> suffix from filename."""
    stem = Path(file_name).stem
    if missing_ratio and stem.endswith(f"_{missing_ratio}"):
        return stem[: -(len(missing_ratio) + 1)]
    return stem


def classify_csv(csv_path: Path, forecasting_root: Path) -> tuple[str, dict[str, str]] | None:
    """
    Return (source_type, extra_fields) or None if unmapped.

    extra_fields keys: imputation_method, missing_type, experiment_group, missing_ratio
    """
    try:
        rel = csv_path.relative_to(forecasting_root)
    except ValueError:
        return None

    parts = rel.parts
    if len(parts) < 2:
        return None

    if parts[0] == "not_missing" and len(parts) == 2:
        return "not_missing", {
            "imputation_method": "",
            "missing_type": "",
            "experiment_group": "",
            "missing_ratio": "",
        }

    if parts[0] == "dataset_with_natural_missing" and len(parts) == 2:
        return "natural_missing", {
            "imputation_method": "",
            "missing_type": "",
            "experiment_group": "",
            "missing_ratio": "",
        }

    if parts[0] == "natural_missing_imputed" and len(parts) == 3:
        return "natural_missing_imputed", {
            "imputation_method": parts[1],
            "missing_type": "",
            "experiment_group": "",
            "missing_ratio": "",
        }

    if parts[0] == "preprocess_missing" and len(parts) >= 3:
        meta = parse_preprocess_relative(Path(*parts[1:]))
        return "preprocess_missing", meta

    return None


def inspect_csv(csv_path: Path) -> tuple[dict | None, str | None]:
    """Load CSV with pandas; return stats dict or None + error message."""
    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as exc:
        return None, str(exc)

    time_col = detect_time_column(list(df.columns))
    numeric = df.select_dtypes(include="number")
    has_nan = bool(numeric.isna().any().any()) if not numeric.empty else bool(df.isna().any().any())

    return {
        "has_nan": has_nan,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "time_column": time_col,
        "value_columns": value_columns_list(list(df.columns), time_col),
    }, None


def build_registry(
    forecasting_root: Path,
    *,
    registry_path: Path,
    unreadable_path: Path,
    unmapped_path: Path,
) -> pd.DataFrame:
    forecasting_root = forecasting_root.resolve()
    if not forecasting_root.is_dir():
        raise FileNotFoundError(f"Forecasting root not found: {forecasting_root}")

    registry_rows: list[dict] = []
    unreadable_rows: list[dict] = []
    unmapped_rows: list[dict] = []

    csv_files = sorted(forecasting_root.rglob("*.csv"))
    total = len(csv_files)

    for i, csv_path in enumerate(csv_files, start=1):
        if i % 200 == 0 or i == total:
            print(f"  progress: {i}/{total} CSVs scanned...", flush=True)

        try:
            rel_path = csv_path.relative_to(REPO_ROOT)
        except ValueError:
            rel_path = csv_path
        file_size_mb = csv_path.stat().st_size / (1024 * 1024)

        classified = classify_csv(csv_path, forecasting_root)
        if classified is None:
            unmapped_rows.append({
                "file_path": str(rel_path),
                "file_name": csv_path.name,
                "reason": "path not under not_missing/, dataset_with_natural_missing/, natural_missing_imputed/<method>/, or preprocess_missing/<method>/",
            })
            continue

        source_type, meta = classified
        base_dataset = infer_base_dataset(csv_path.name, meta.get("missing_ratio", ""))
        if source_type in ("not_missing", "natural_missing", "natural_missing_imputed"):
            base_dataset = csv_path.stem

        stats, err = inspect_csv(csv_path)
        if stats is None:
            unreadable_rows.append({
                "file_path": str(rel_path),
                "file_name": csv_path.name,
                "error": err or "unknown",
            })
            continue

        registry_rows.append({
            "base_dataset": base_dataset,
            "source_type": source_type,
            "imputation_method": meta.get("imputation_method", ""),
            "missing_type": meta.get("missing_type", ""),
            "experiment_group": meta.get("experiment_group", ""),
            "missing_ratio": meta.get("missing_ratio", ""),
            "file_path": str(rel_path).replace("\\", "/"),
            "file_name": csv_path.name,
            "has_nan": stats["has_nan"],
            "n_rows": stats["n_rows"],
            "n_columns": stats["n_columns"],
            "time_column": stats["time_column"],
            "value_columns": stats["value_columns"],
            "file_size_mb": round(file_size_mb, 6),
        })

    registry_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "base_dataset",
        "source_type",
        "imputation_method",
        "missing_type",
        "experiment_group",
        "missing_ratio",
        "file_path",
        "file_name",
        "has_nan",
        "n_rows",
        "n_columns",
        "time_column",
        "value_columns",
        "file_size_mb",
    ]
    registry_df = pd.DataFrame(registry_rows, columns=columns)
    registry_df.to_csv(registry_path, index=False)

    unreadable_cols = ["file_path", "file_name", "error"]
    unmapped_cols = ["file_path", "file_name", "reason"]
    pd.DataFrame(unreadable_rows, columns=unreadable_cols).to_csv(unreadable_path, index=False)
    pd.DataFrame(unmapped_rows, columns=unmapped_cols).to_csv(unmapped_path, index=False)

    return registry_df


def _read_sidecar_csv(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def print_summary(
    registry: pd.DataFrame,
    *,
    unreadable_path: Path,
    unmapped_path: Path,
    registry_path: Path,
    elapsed_sec: float,
) -> None:
    unreadable = _read_sidecar_csv(unreadable_path)
    unmapped = _read_sidecar_csv(unmapped_path)

    print("\n========== REGISTRY SUMMARY ==========")
    print(f"registry: {registry_path}")
    print(f"elapsed_seconds: {elapsed_sec:.1f}")
    print(f"registered variants: {len(registry)}")
    print(f"unreadable: {len(unreadable)}")
    print(f"unmapped: {len(unmapped)}")

    if len(registry):
        print("\nby source_type:")
        print(registry["source_type"].value_counts().to_string())
        pm = registry[registry["source_type"] == "preprocess_missing"]
        if len(pm):
            print("\npreprocess_missing by imputation_method:")
            print(pm["imputation_method"].value_counts().to_string())
            print("\npreprocess_missing by missing_type:")
            print(pm["missing_type"].value_counts(dropna=False).to_string())

    if len(unreadable):
        print(f"\nunreadable list: {unreadable_path}")
    if len(unmapped):
        print(f"unmapped list: {unmapped_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--forecasting-dir",
        type=Path,
        default=DEFAULT_FORECASTING,
        help="Root to scan (default: dataset/forecasting)",
    )
    p.add_argument(
        "--registry-out",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="Output registry CSV",
    )
    p.add_argument(
        "--unreadable-out",
        type=Path,
        default=DEFAULT_UNREADABLE,
        help="Unreadable files CSV",
    )
    p.add_argument(
        "--unmapped-out",
        type=Path,
        default=DEFAULT_UNMAPPED,
        help="Unmapped files CSV",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    forecasting = args.forecasting_dir if args.forecasting_dir.is_absolute() else REPO_ROOT / args.forecasting_dir
    registry_out = args.registry_out if args.registry_out.is_absolute() else REPO_ROOT / args.registry_out
    unreadable_out = args.unreadable_out if args.unreadable_out.is_absolute() else REPO_ROOT / args.unreadable_out
    unmapped_out = args.unmapped_out if args.unmapped_out.is_absolute() else REPO_ROOT / args.unmapped_out

    print(f"Scanning: {forecasting.resolve()}")
    t0 = time.perf_counter()
    try:
        registry = build_registry(
            forecasting,
            registry_path=registry_out,
            unreadable_path=unreadable_out,
            unmapped_path=unmapped_out,
        )
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - t0
    print_summary(
        registry,
        unreadable_path=unreadable_out,
        unmapped_path=unmapped_out,
        registry_path=registry_out,
        elapsed_sec=elapsed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
