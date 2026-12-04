from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ts_missing_benchmark.data.data_source import (  # noqa: E402
    LocalDataSource,
    VariantQuery,
)


class LocalDataSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = LocalDataSource(repo_root=PROJECT_ROOT)
        registry_path = PROJECT_ROOT / "dataset" / "forecasting" / "DATA_REGISTRY.csv"
        if not registry_path.is_file():
            raise unittest.SkipTest("DATA_REGISTRY.csv not found")

    def test_list_base_datasets_from_metadata(self) -> None:
        names = self.source.list_base_datasets()
        self.assertIn("ETTh1", names)
        self.assertGreaterEqual(len(names), 12)

    def test_resolve_clean_not_missing(self) -> None:
        resolved = self.source.resolve_clean("ETTh1")
        self.assertTrue(resolved.file_path.is_file())
        self.assertEqual(resolved.source_type, "not_missing")
        self.assertTrue(resolved.is_clean)

    def test_resolve_preprocess_variant(self) -> None:
        resolved = self.source.resolve(
            VariantQuery(
                base_dataset="ETTh1",
                missing_type="point_missing",
                missing_ratio=0.3,
                imputation_method="Mean_imputation",
            )
        )
        self.assertTrue(resolved.file_path.is_file())
        self.assertEqual(resolved.source_type, "preprocess_missing")
        self.assertEqual(resolved.imputation_method, "Mean_imputation")

    def test_load_returns_benchmark_dataset(self) -> None:
        dataset = self.source.load(
            VariantQuery(
                base_dataset="ETTh1",
                source_type="not_missing",
            ),
            feature_columns=["OT"],
        )
        self.assertEqual(dataset.num_features, 1)
        self.assertGreater(dataset.num_timesteps, 0)

    def test_resolve_natural_missing(self) -> None:
        resolved = self.source.resolve_natural("PhysioNet2012")
        self.assertTrue(resolved.file_path.is_file())
        self.assertEqual(resolved.source_type, "natural_missing")
        self.assertEqual(resolved.imputation_method, "")

    def test_unknown_base_dataset_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.source.get_metadata("Not_A_Real_Dataset")


if __name__ == "__main__":
    unittest.main()
