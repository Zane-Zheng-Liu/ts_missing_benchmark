"""Reorganize forecasting CSVs into benchmark_data/ (copy-only, non-destructive).

Run from repository root:
  python organize_benchmark_data.py --dry-run
  python organize_benchmark_data.py
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Repository layout (relative to repo root)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
FORECASTING = REPO_ROOT / "dataset" / "forecasting"
NOT_MISSING_DIR = FORECASTING / "not_missing"
ORIGINAL_DIR = FORECASTING / "original"
PREPROCESS_MISSING = FORECASTING / "preprocess_missing"
WITHOUT_IMPUTATION = PREPROCESS_MISSING / "without_imputation"
DEFAULT_OUTPUT = REPO_ROOT / "benchmark_data"

TIME_COL = "date"

# Canonical slug for each benchmark dataset (stem without .csv).
DATASET_STEM_TO_SLUG: dict[str, str] = {
    "Covid-19": "covid_19",
    "electricity": "electricity",
    "ETTh1": "etth1",
    "ETTh2": "etth2",
    "ETTm1": "ettm1",
    "ETTm2": "ettm2",
    "exchange_rate": "exchange_rate",
    "national_illness": "national_illness",
    "NN5": "nn5",
    "Solar": "solar",
    "traffic": "traffic",
    "weather": "weather",
    # Natural-missing only (original/ copy, no synthetic missing tree).
    "PhysioNet2012": "physionet2012",
    "PhysioNet2019": "physionet2019",
    "Air_Quality": "air_quality",
    "Human_Activity": "human_activity",
}

SYNTHETIC_STEMS = frozenset(
    k for k in DATASET_STEM_TO_SLUG if k not in {
        "PhysioNet2012", "PhysioNet2019", "Air_Quality", "Human_Activity",
    }
)

# preprocess_missing/<dir>/ -> imputed/<method>/
IMPUTATION_DIR_TO_METHOD: dict[str, str] = {
    "zero_imputation": "zero",
    "Mean_imputation": "mean",
    "Linear_imputation": "linear",
    "Ffill_imputation": "ffill",
    "KNN_imputation": "knn",
    "MICE_imputation": "mice",
    "MF_imputation": "matrix_factorization",
    "BRITS_imputation": "brits",
    "SAITS_imputation": "saits",
    "CSDI_imputation": "csdi",
    "GP-VAE_imputation": "gp_vae",
    "rGAIN_imputation": "rgain",
}

# Relative path under without_imputation/ -> missing_type slug.
MISSING_REL_PREFIXES: tuple[tuple[str, str], ...] = (
    ("point_missing", "point"),
    ("block_missing/row_missing", "block_row"),
    ("block_missing/subsequence_missing", "block_subsequence"),
    ("Irregular_missing/Main_Experimental_73", "irregular_73"),
)

RATIO_DIR_RE = re.compile(r"^ratio_(?P<ratio>[0-9]+(?:\.[0-9]+)?)$")


@dataclass(frozen=True)
class MissingLocation:
    """Parsed target location for one missing scenario CSV."""

    dataset_stem: str
    dataset_slug: str
    missing_type: str
    ratio: str
    ratio_tag: str  # directory tag, e.g. "0.1"


@dataclass(frozen=True)
class CopyAction:
    """One planned copy/write operation."""

    src: Path
    dst: Path
    kind: str  # original | missing_data | mask | missing_meta | imputed_data | imputed_meta


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("organize_benchmark_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def stem_to_slug(stem: str) -> str | None:
    return DATASET_STEM_TO_SLUG.get(stem)


def parse_missing_csv_path(rel: Path) -> MissingLocation | None:
    """Map without_imputation/<...>/ratio_x/file.csv -> MissingLocation."""
    parts = rel.parts
    if len(parts) < 3:
        return None

    rel_str = rel.as_posix()
    missing_type: str | None = None
    prefix_len = 0
    for prefix, mt in MISSING_REL_PREFIXES:
        if rel_str.startswith(prefix + "/"):
            missing_type = mt
            prefix_len = len(prefix.split("/"))
            break
    if missing_type is None:
        return None

    # parts after prefix: ratio_x, filename.csv
    rest = parts[prefix_len:]
    if len(rest) != 2:
        return None

    ratio_dir, filename = rest[0], rest[1]
    m = RATIO_DIR_RE.match(ratio_dir)
    if not m:
        return None
    ratio = m.group("ratio")
    ratio_tag = ratio_dir[len("ratio_") :]

    if not filename.endswith(".csv"):
        return None
    stem_part = filename[: -len(".csv")]
    expected_suffix = f"_{ratio_tag}"
    if not stem_part.endswith(expected_suffix):
        return None
    dataset_stem = stem_part[: -len(expected_suffix)]

    slug = stem_to_slug(dataset_stem)
    if slug is None or dataset_stem not in SYNTHETIC_STEMS:
        return None

    return MissingLocation(
        dataset_stem=dataset_stem,
        dataset_slug=slug,
        missing_type=missing_type,
        ratio=ratio,
        ratio_tag=ratio_dir.replace("ratio_", ""),
    )


def target_missing_dir(out_root: Path, loc: MissingLocation) -> Path:
    return (
        out_root
        / loc.dataset_slug
        / "missing"
        / loc.missing_type
        / f"ratio_{loc.ratio_tag}"
    )


def imputed_path(out_root: Path, loc: MissingLocation, method: str) -> Path:
    return (
        out_root
        / loc.dataset_slug
        / "imputed"
        / loc.missing_type
        / f"ratio_{loc.ratio_tag}"
        / method
    )


def numeric_columns(df: pd.DataFrame) -> list[str]:
    if TIME_COL in df.columns:
        return [c for c in df.columns if c != TIME_COL]
    return list(df.columns)


def compute_mask(original: pd.DataFrame, missing: pd.DataFrame) -> pd.DataFrame:
    """Build mask.csv: 1 = observed, 0 = missing (NaN in missing data.csv)."""
    if list(original.columns) != list(missing.columns):
        raise ValueError("column mismatch between original and missing tables")
    if len(original) != len(missing):
        raise ValueError("row count mismatch between original and missing tables")

    mask = pd.DataFrame(index=missing.index)
    for col in missing.columns:
        if col == TIME_COL:
            mask[col] = 1
        elif pd.api.types.is_numeric_dtype(missing[col]):
            mask[col] = missing[col].notna().astype(np.int8)
        else:
            mask[col] = missing[col].notna().astype(np.int8)
    return mask


def missing_stats(missing: pd.DataFrame) -> dict:
    cols = numeric_columns(missing)
    if not cols:
        return {"missing_cells": 0, "total_cells": 0, "missing_ratio": 0.0}
    arr = missing[cols].to_numpy(dtype=float, copy=False)
    nan_count = int(np.isnan(arr).sum())
    total = int(arr.size)
    return {
        "missing_cells": nan_count,
        "total_cells": total,
        "missing_ratio": (nan_count / total) if total else 0.0,
    }


def write_json(path: Path, payload: dict, *, dry_run: bool, logger: logging.Logger) -> None:
    if dry_run:
        logger.info("[dry-run] would write JSON %s", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    logger.info("WROTE JSON %s", path)


def copy_file(
    src: Path,
    dst: Path,
    *,
    dry_run: bool,
    overwrite: bool,
    logger: logging.Logger,
) -> bool:
    """Copy src -> dst. Returns True if copied or would copy."""
    if not src.is_file():
        return False
    if dst.exists() and not overwrite:
        logger.info("SKIP exists %s", dst)
        return False
    if dry_run:
        logger.info("[dry-run] COPY %s -> %s", src, dst)
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    logger.info("COPY %s -> %s", src, dst)
    return True


def record_unmapped(unmapped_path: Path, src: Path, reason: str, *, dry_run: bool) -> None:
    line = f"{src}\t{reason}\n"
    if dry_run:
        return
    unmapped_path.parent.mkdir(parents=True, exist_ok=True)
    with unmapped_path.open("a", encoding="utf-8") as f:
        f.write(line)


def organize_originals(
    out_root: Path,
    *,
    dry_run: bool,
    overwrite: bool,
    logger: logging.Logger,
    unmapped_path: Path,
    actions: list[CopyAction],
) -> None:
    # Synthetic pipeline: clean baseline from not_missing/.
    if NOT_MISSING_DIR.is_dir():
        for src in sorted(NOT_MISSING_DIR.glob("*.csv")):
            stem = src.stem
            slug = stem_to_slug(stem)
            if slug is None or stem not in SYNTHETIC_STEMS:
                record_unmapped(unmapped_path, src, "unknown or non-synthetic dataset stem", dry_run=dry_run)
                continue
            dst = out_root / slug / "original" / "data.csv"
            actions.append(CopyAction(src, dst, "original"))
            copy_file(src, dst, dry_run=dry_run, overwrite=overwrite, logger=logger)

    # Natural-missing datasets: copy from original/ only.
    natural = ("PhysioNet2012", "PhysioNet2019", "Air_Quality", "Human_Activity")
    for stem in natural:
        src = ORIGINAL_DIR / f"{stem}.csv"
        if not src.is_file():
            record_unmapped(unmapped_path, src, "natural dataset file not found", dry_run=dry_run)
            continue
        slug = stem_to_slug(stem)
        assert slug is not None
        dst = out_root / slug / "original" / "data.csv"
        actions.append(CopyAction(src, dst, "original"))
        copy_file(src, dst, dry_run=dry_run, overwrite=overwrite, logger=logger)


def load_original_cache() -> dict[str, pd.DataFrame]:
    """Load original tables from not_missing for mask generation."""
    cache: dict[str, pd.DataFrame] = {}
    for stem in SYNTHETIC_STEMS:
        slug = stem_to_slug(stem)
        assert slug is not None
        src = NOT_MISSING_DIR / f"{stem}.csv"
        if src.is_file():
            cache[slug] = pd.read_csv(src, low_memory=False)
    return cache


def organize_missing(
    out_root: Path,
    original_cache: dict[str, pd.DataFrame],
    *,
    dry_run: bool,
    overwrite: bool,
    logger: logging.Logger,
    unmapped_path: Path,
    actions: list[CopyAction],
) -> None:
    if not WITHOUT_IMPUTATION.is_dir():
        logger.warning("without_imputation not found: %s", WITHOUT_IMPUTATION)
        return

    for src in sorted(WITHOUT_IMPUTATION.rglob("*.csv")):
        rel = src.relative_to(WITHOUT_IMPUTATION)
        loc = parse_missing_csv_path(rel)
        if loc is None:
            record_unmapped(unmapped_path, src, "cannot parse missing path or filename", dry_run=dry_run)
            continue

        out_dir = target_missing_dir(out_root, loc)
        dst_data = out_dir / "data.csv"
        dst_mask = out_dir / "mask.csv"
        dst_meta = out_dir / "metadata.json"

        actions.append(CopyAction(src, dst_data, "missing_data"))
        copied = copy_file(src, dst_data, dry_run=dry_run, overwrite=overwrite, logger=logger)
        if not copied and not dst_data.exists() and not dry_run:
            continue

        if dry_run:
            logger.info("[dry-run] would write mask %s", dst_mask)
            logger.info("[dry-run] would write JSON %s", dst_meta)
            continue

        # Mask + metadata need pandas reads (execute mode only).
        try:
            missing_df = pd.read_csv(src, low_memory=False)
            original_df = original_cache.get(loc.dataset_slug)
            if original_df is None:
                record_unmapped(unmapped_path, src, f"no original baseline for slug={loc.dataset_slug}", dry_run=dry_run)
                continue

            mask_df = compute_mask(original_df, missing_df)
            stats = missing_stats(missing_df)
            meta = {
                "schema_version": "benchmark_data_package_v1",
                "role": "missing",
                "dataset_stem": loc.dataset_stem,
                "dataset_slug": loc.dataset_slug,
                "missing_type": loc.missing_type,
                "ratio": float(loc.ratio),
                "ratio_dir": f"ratio_{loc.ratio_tag}",
                "source_path": str(src.relative_to(REPO_ROOT)),
                "time_col": TIME_COL,
                "rows": int(len(missing_df)),
                "columns": list(missing_df.columns),
                "numeric_column_count": len(numeric_columns(missing_df)),
                "organized_at_utc": datetime.now(UTC).isoformat(),
                **stats,
            }

            if overwrite or not dst_mask.exists():
                out_dir.mkdir(parents=True, exist_ok=True)
                mask_df.to_csv(dst_mask, index=False)
                logger.info("WROTE mask %s", dst_mask)
            else:
                logger.info("SKIP exists %s", dst_mask)
            write_json(dst_meta, meta, dry_run=False, logger=logger)

        except Exception as exc:
            record_unmapped(unmapped_path, src, f"mask/metadata failed: {exc}", dry_run=dry_run)
            logger.exception("Failed mask/metadata for %s", src)


def organize_imputed(
    out_root: Path,
    *,
    dry_run: bool,
    overwrite: bool,
    logger: logging.Logger,
    unmapped_path: Path,
    actions: list[CopyAction],
) -> None:
    for method_dir, method_slug in IMPUTATION_DIR_TO_METHOD.items():
        root = PREPROCESS_MISSING / method_dir
        if not root.is_dir():
            logger.warning("imputation dir missing: %s", root)
            continue

        for src in sorted(root.rglob("*.csv")):
            rel = src.relative_to(root)
            loc = parse_missing_csv_path(rel)
            if loc is None:
                record_unmapped(unmapped_path, src, f"cannot map imputed file ({method_dir})", dry_run=dry_run)
                continue

            out_dir = imputed_path(out_root, loc, method_slug)
            dst_data = out_dir / "data.csv"
            dst_meta = out_dir / "metadata.json"

            actions.append(CopyAction(src, dst_data, "imputed_data"))
            copy_file(src, dst_data, dry_run=dry_run, overwrite=overwrite, logger=logger)

            if dry_run:
                logger.info("[dry-run] would write JSON %s", dst_meta)
                continue

            try:
                imputed_df = pd.read_csv(src, low_memory=False)
                stats = missing_stats(imputed_df)
                remaining_nan = stats["missing_cells"]
                meta = {
                    "schema_version": "benchmark_data_package_v1",
                    "role": "imputed",
                    "dataset_stem": loc.dataset_stem,
                    "dataset_slug": loc.dataset_slug,
                    "missing_type": loc.missing_type,
                    "ratio": float(loc.ratio),
                    "ratio_dir": f"ratio_{loc.ratio_tag}",
                    "imputation_method": method_slug,
                    "imputation_source_dir": method_dir,
                    "source_path": str(src.relative_to(REPO_ROOT)),
                    "missing_counterpart": str(
                        (target_missing_dir(out_root, loc) / "data.csv").relative_to(out_root)
                    ),
                    "time_col": TIME_COL,
                    "rows": int(len(imputed_df)),
                    "columns": list(imputed_df.columns),
                    "remaining_nan_after_imputation": remaining_nan,
                    "organized_at_utc": datetime.now(UTC).isoformat(),
                }
                write_json(dst_meta, meta, dry_run=dry_run, logger=logger)
            except Exception as exc:
                record_unmapped(unmapped_path, src, f"imputed metadata failed: {exc}", dry_run=dry_run)


def print_summary(actions: list[CopyAction], *, dry_run: bool) -> None:
    from collections import Counter

    counts = Counter(a.kind for a in actions)
    print("\n========== SUMMARY ==========")
    print(f"mode: {'dry-run' if dry_run else 'execute'}")
    for kind, n in sorted(counts.items()):
        print(f"  {kind}: {n}")
    print(f"  total actions: {len(actions)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output root (default: {DEFAULT_OUTPUT.relative_to(REPO_ROOT)})",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview operations without copying or writing files.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files under output-dir.",
    )
    p.add_argument(
        "--log-file",
        type=Path,
        default=REPO_ROOT / "logs" / "organize_benchmark_data.log",
        help="Log file path.",
    )
    p.add_argument(
        "--unmapped-file",
        type=Path,
        default=REPO_ROOT / "unmapped_files.txt",
        help="Append-only list of skipped source paths.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_root = args.output_dir if args.output_dir.is_absolute() else (REPO_ROOT / args.output_dir)
    out_root = out_root.resolve()

    if not args.dry_run:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        if args.unmapped_file.exists():
            args.unmapped_file.unlink()

    logger = setup_logging(args.log_file if not args.dry_run else REPO_ROOT / "logs" / "organize_benchmark_data.dryrun.log")
    logger.info("output_dir=%s dry_run=%s overwrite=%s", out_root, args.dry_run, args.overwrite)

    actions: list[CopyAction] = []

    organize_originals(
        out_root,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        logger=logger,
        unmapped_path=args.unmapped_file,
        actions=actions,
    )
    organize_missing(
        out_root,
        load_original_cache() if not args.dry_run else {},
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        logger=logger,
        unmapped_path=args.unmapped_file,
        actions=actions,
    )
    organize_imputed(
        out_root,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        logger=logger,
        unmapped_path=args.unmapped_file,
        actions=actions,
    )

    print_summary(actions, dry_run=args.dry_run)
    if not args.dry_run:
        logger.info("Done. Unmapped entries: %s", args.unmapped_file)
    else:
        print(f"\nNo files written. Log: logs/organize_benchmark_data.dryrun.log")
        print(f"Unmapped would be recorded at: {args.unmapped_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
