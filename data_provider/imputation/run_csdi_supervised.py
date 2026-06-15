"""Run CSDI batch until every source CSV has an output; restart after crashes/sleep."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
CSDI_SCRIPT = SCRIPT_DIR / "CSDI_imputation.py"
SOURCE_ROOT = REPO_ROOT / "dataset/forecasting/preprocess_missing/without_imputation"
TARGET_ROOT = REPO_ROOT / "dataset/forecasting/preprocess_missing/CSDI_imputation"
LOG_DIR = REPO_ROOT / "logs"
SUPERVISOR_LOG = LOG_DIR / "csdi_supervisor.log"
CHILD_LOG = LOG_DIR / "csdi_child_supervised.log"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _count_csv(root: Path) -> int:
    return sum(1 for _ in root.rglob("*.csv"))


def _append_supervisor(line: str) -> None:
    SUPERVISOR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUPERVISOR_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def main() -> int:
    if not CSDI_SCRIPT.is_file():
        raise SystemExit(f"CSDI script not found: {CSDI_SCRIPT}")
    if not SOURCE_ROOT.is_dir():
        raise SystemExit(f"Source directory not found: {SOURCE_ROOT}")

    expected = _count_csv(SOURCE_ROOT)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    run_idx = 0
    while True:
        done = _count_csv(TARGET_ROOT)
        stamp = _utc_stamp()
        msg = f"[{stamp}] progress csv_outputs={done} expected={expected} supervised_run={run_idx}"
        print(msg, flush=True)
        _append_supervisor(msg)

        if done >= expected:
            fin = f"[{stamp}] COMPLETE all {expected} outputs present."
            print(fin, flush=True)
            _append_supervisor(fin)
            return 0

        run_idx += 1
        start_msg = f"[{stamp}] starting child run #{run_idx} -> logging merged stdout/stderr to {CHILD_LOG}"
        print(start_msg, flush=True)
        _append_supervisor(start_msg)

        cmd = [
            sys.executable,
            str(CSDI_SCRIPT),
            "--skip-existing",
            "--quiet-chunks",
            "--device",
            "cuda",
        ]
        with CHILD_LOG.open("a", encoding="utf-8", errors="replace") as log_handle:
            log_handle.write(f"\n===== supervised child run #{run_idx} {_utc_stamp()} =====\n")
            log_handle.flush()
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )

        exit_msg = f"[{_utc_stamp()}] child exit_code={proc.returncode}"
        print(exit_msg, flush=True)
        _append_supervisor(exit_msg)

        time.sleep(10)


if __name__ == "__main__":
    raise SystemExit(main())
