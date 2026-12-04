"""Append S4M per-epoch losses parsed from official training logs.

Official S4M training does not write ``*.history.csv`` sidecars, so
``collect_epoch_history.py`` misses it.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

HEAD = re.compile(r"model=s4m dataset=(\S+) lookback=(\d+)")
EPOCH = re.compile(
    r"Epoch: (\d+), Steps: \d+ \| Train Loss: ([\d.eE+-]+) Vali Loss: ([\d.eE+-]+)"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    runs: dict[tuple[str, int], dict] = {}
    for log in sorted(args.logs):
        current = None
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            match = HEAD.search(line)
            if match:
                current = (match.group(1), int(match.group(2)))
                continue
            match = EPOCH.search(line)
            if match and current:
                if int(match.group(1)) == 1:
                    runs[current] = {"log": str(log), "rows": []}
                if current in runs:
                    runs[current]["rows"].append(
                        (int(match.group(1)), float(match.group(2)), float(match.group(3)))
                    )

    rows = []
    for (dataset, lookback), info in sorted(runs.items()):
        best = min(r[2] for r in info["rows"])
        for epoch, train_loss, val_loss in info["rows"]:
            rows.append(
                {
                    "model_id": "s4m",
                    "base_dataset": dataset,
                    "lookback": lookback,
                    "horizon": args.horizon,
                    "seed": args.seed,
                    "epoch": epoch,
                    "train_mse": train_loss,
                    "val_mse": val_loss,
                    "is_best": val_loss == best,
                    "history_csv": info["log"],
                }
            )
        print(f"s4m {dataset} lookback={lookback} epochs={len(info['rows'])}")

    frame = pd.read_csv(args.history)
    frame = frame[frame["model_id"] != "s4m"]
    frame = pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)
    frame.to_csv(args.history, index=False)
    tasks = frame[["model_id", "base_dataset", "lookback"]].drop_duplicates()
    print(f"wrote {args.history} tasks={len(tasks)} rows={len(frame)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
