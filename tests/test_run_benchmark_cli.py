from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_benchmark import _resolve_base_datasets, _resolve_rq_ids


class RunBenchmarkCliTests(unittest.TestCase):
    def test_resolve_rq_ids(self) -> None:
        self.assertEqual(_resolve_rq_ids("rq2"), ("exp_1", "exp_2"))
        self.assertEqual(
            _resolve_rq_ids("rq1"),
            ("exp_2", "exp_3", "exp_4", "exp_5"),
        )
        self.assertEqual(_resolve_rq_ids("rq1_natural"), ("exp_2", "exp_6"))

    def test_resolve_base_datasets_with_alias(self) -> None:
        aliases = {"ETT_m1": "ETTm1", "Weather": "weather"}
        resolved = _resolve_base_datasets(["ETT_m1", "weather"], aliases)
        self.assertEqual(resolved, ("ETTm1", "weather"))


if __name__ == "__main__":
    unittest.main()
