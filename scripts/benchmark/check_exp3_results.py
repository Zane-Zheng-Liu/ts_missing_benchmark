"""Check EXP-3 evaluation results for failures and missing artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = REPO_ROOT / "outputs" / "benchmark_results" / "exp3"
EXPECTED_MODELS = 14
EXPECTED_RUNS = 448


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root: Path = args.root
    if not root.is_dir():
        print(f"ERROR: directory not found: {root}")
        return 1

    result_files = sorted(root.glob("*_results.csv"))
    total_ok = 0
    total_fail = 0
    failed_frames: list[pd.DataFrame] = []

    print(f"=== EXP-3 results check: {root} ===\n")
    for path in result_files:
        df = pd.read_csv(path)
        if "run_status" in df.columns:
            ok = int((df["run_status"] == "success").sum())
            fail = int((df["run_status"] == "failed").sum())
            if fail:
                failed_frames.append(df[df["run_status"] == "failed"])
        else:
            ok, fail = len(df), 0
        total_ok += ok
        total_fail += fail
        print(f"{path.name:35s} ok={ok:3d} fail={fail:3d} rows={len(df)}")

    print(f"\nmodels_with_csv: {len(result_files)}/{EXPECTED_MODELS}")
    print(f"total_runs: ok={total_ok} fail={total_fail} (expect {EXPECTED_RUNS} ok, 0 fail)")

    summary_path = root / "pipeline_summary.csv"
    if summary_path.is_file():
        summary = pd.read_csv(summary_path)
        print("\n=== pipeline_summary ===")
        print(
            summary[["model_id", "total_runs", "success_runs", "failed_runs"]].to_string(
                index=False
            )
        )
        summary_fail = int(summary["failed_runs"].sum())
        if summary_fail:
            print(f"WARNING: pipeline_summary failed_runs total = {summary_fail}")

    if failed_frames:
        print("\n=== failed run details ===")
        cols = [
            c
            for c in [
                "model_id",
                "base_dataset",
                "missing_scenario",
                "lookback",
                "error_type",
                "error_message",
            ]
            if c in failed_frames[0].columns
        ]
        print(pd.concat(failed_frames, ignore_index=True)[cols].to_string(index=False))
    else:
        print("\nNo failed runs in *_results.csv files.")

    print("\n=== process artifacts ===")
    for name in [
        "eval_window_history.csv",
        "eval_horizon_history.csv",
        "training_epoch_history.csv",
    ]:
        path = root / name
        if path.is_file():
            rows = len(pd.read_csv(path))
            print(f"{name}: {rows} rows ({path.stat().st_size / 1024 / 1024:.1f} MB)")
        else:
            print(f"{name}: MISSING")

    success = (
        total_fail == 0
        and len(result_files) == EXPECTED_MODELS
        and total_ok == EXPECTED_RUNS
    )
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())
