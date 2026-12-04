"""Merge partial EXP-6 eval directories into one result set.

Later --part directories override earlier ones per (model_id, base_dataset, lookback).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

KEY = ["model_id", "base_dataset", "lookback"]


def _read_parts(parts: list[Path], name_glob: str) -> list[pd.DataFrame]:
    frames = []
    for order, part in enumerate(parts):
        for path in sorted(part.glob(name_glob)):
            if path.name == "pipeline_summary.csv":
                continue
            frame = pd.read_csv(path)
            frame["_order"] = order
            frames.append(frame)
    return frames


def _latest_keys(results: pd.DataFrame) -> pd.DataFrame:
    return results.sort_values("_order").drop_duplicates(KEY, keep="last")[KEY + ["_order"]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=84)
    args = parser.parse_args()

    result_frames = _read_parts(args.part, "*_results.csv")
    if not result_frames:
        raise SystemExit("No *_results.csv found in parts.")
    results = pd.concat(result_frames, ignore_index=True)
    keep = _latest_keys(results)
    results = results.merge(keep, on=KEY + ["_order"], how="inner")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for model_id, frame in results.groupby("model_id"):
        frame.drop(columns="_order").sort_values(["base_dataset", "lookback"]).to_csv(
            args.output_dir / f"{model_id}_results.csv", index=False
        )

    summary = (
        results.groupby("model_id")
        .apply(
            lambda df: pd.Series(
                {
                    "total_runs": len(df),
                    "success_runs": int((df["run_status"] == "success").sum()),
                    "failed_runs": int((df["run_status"] != "success").sum()),
                    "mean_mse": df.loc[df["run_status"] == "success", "mse"].mean(),
                    "mean_mae": df.loc[df["run_status"] == "success", "mae"].mean(),
                }
            )
        )
        .reset_index()
    )
    summary.to_csv(args.output_dir / "pipeline_summary.csv", index=False)

    for name in ("eval_window_history.csv", "eval_horizon_history.csv"):
        frames = []
        for order, part in enumerate(args.part):
            path = part / name
            if path.is_file():
                frame = pd.read_csv(path)
                frame["_order"] = order
                frames.append(frame)
        if not frames:
            print(f"skip {name}: not found")
            continue
        history = pd.concat(frames, ignore_index=True)
        history = history.merge(keep, on=KEY + ["_order"], how="inner")
        history.drop(columns="_order").to_csv(args.output_dir / name, index=False)
        covered = history[KEY].drop_duplicates()
        print(f"{name}: rows={len(history)} runs_covered={len(covered)}")

    ok = int((results["run_status"] == "success").sum())
    print(f"results rows={len(results)} success={ok} expected={args.expected}")
    failed = results[results["run_status"] != "success"]
    if len(failed):
        print(failed[KEY + ["run_status"]].to_string(index=False))
    return 0 if ok == args.expected and len(results) == args.expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
