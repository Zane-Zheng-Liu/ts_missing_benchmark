"""Build a wide-format CSV for PhysioNet/CinC Challenge 2019 training data.

Source layout (downloaded by ``data_provider/preprocess/download_physionet2019.py``):
    dataset/PhysioNet/2019/training_setA/p<id>.psv
    dataset/PhysioNet/2019/training_setB/p<id>.psv

Each ``.psv`` file is a header-bearing pipe-separated table where:
- Each row is one *hour* in the ICU for that patient (already hourly aligned).
- Columns are 40 clinical variables + 6 demographic / admin variables +
  ``SepsisLabel`` (0/1, the prediction target).

Unlike PhysioNet 2012, the 2019 data is already on a regular hourly grid
per patient, so the "wide" form is straightforward: stack all patients
into a single table, prepend ``RecordID`` (parsed from the filename) and
``hospital`` (A or B), and use ``ICULOS`` as the time index.

Output: ``dataset/forecasting/PhysioNet2019.csv``
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd


CLINICAL_COLUMNS = [
    # Vital signs (8)
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2",
    # Lab values (26)
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2",
    "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine",
    "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
    "Potassium", "Bilirubin_total", "TroponinI",
    "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets",
]
DEMOGRAPHIC_COLUMNS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
LABEL_COLUMN = "SepsisLabel"

EXPECTED_COLUMNS = CLINICAL_COLUMNS + DEMOGRAPHIC_COLUMNS + [LABEL_COLUMN]


def _load_set(set_dir: Path, hospital_label: str) -> pd.DataFrame:
    files = sorted(set_dir.glob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files found under {set_dir}")

    print(f"  loading {len(files):,} patient files from {set_dir.name}...", flush=True)
    frames: list[pd.DataFrame] = []
    for fp in files:
        df = pd.read_csv(fp, sep="|")
        df["RecordID"] = int(fp.stem.lstrip("p"))
        df["hospital"] = hospital_label
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    return out


def build_wide_table(root: Path) -> pd.DataFrame:
    set_a = _load_set(root / "training_setA", "A")
    set_b = _load_set(root / "training_setB", "B")
    df = pd.concat([set_a, set_b], ignore_index=True)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns from PhysioNet 2019: {missing}")

    leading = ["RecordID", "hospital", "ICULOS", LABEL_COLUMN]
    static_demo = [c for c in DEMOGRAPHIC_COLUMNS if c != "ICULOS"]
    column_order = leading + static_demo + CLINICAL_COLUMNS
    df = df[column_order].sort_values(["hospital", "RecordID", "ICULOS"]).reset_index(drop=True)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dataset/PhysioNet/2019"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/forecasting/PhysioNet2019.csv"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite {args.output}. Pass --overwrite to replace."
        )

    t0 = time.perf_counter()
    df = build_wide_table(args.root)
    build_elapsed = time.perf_counter() - t0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    n_patients = df["RecordID"].nunique()
    sepsis_patients = df.groupby("RecordID")["SepsisLabel"].max().sum()
    nan_cells = df[CLINICAL_COLUMNS].isna().sum().sum()
    nan_density = nan_cells / (len(df) * len(CLINICAL_COLUMNS))

    print(f"\nWrote {args.output}")
    print(f"  rows                  : {len(df):,}  (one row = one ICU hour)")
    print(f"  columns               : {df.shape[1]}")
    print(f"  patients              : {n_patients:,}")
    print(f"  patients in setA / setB: "
          f"{df[df['hospital']=='A']['RecordID'].nunique():,} / "
          f"{df[df['hospital']=='B']['RecordID'].nunique():,}")
    print(f"  septic patients       : {int(sepsis_patients):,}  "
          f"({sepsis_patients/n_patients:.2%})")
    print(f"  median ICU hours      : {df.groupby('RecordID')['ICULOS'].max().median():.0f}")
    print(f"  clinical NaN density  : {nan_density:.1%}")
    print(f"  build time            : {build_elapsed:.1f}s")
    print(f"  file size             : {args.output.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
