"""Backward-compatible CLI entry for the v0.1 benchmark runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TARGET = _REPO_ROOT / "exp" / "run_benchmark.py"


def main() -> int:
    if not _TARGET.is_file():
        raise SystemExit(f"Benchmark runner not found: {_TARGET}")
    return subprocess.call([sys.executable, str(_TARGET), *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
