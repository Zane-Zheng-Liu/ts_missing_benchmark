"""Run synthetic end-to-end sanity check for the v0.1 benchmark package."""

from __future__ import annotations

import sys
from pathlib import Path

_EXP_ROOT = Path(__file__).resolve().parents[1]
if str(_EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXP_ROOT))

from ts_missing_benchmark.pipeline.sanity_check import main

if __name__ == "__main__":
    main()
