from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ts_missing_benchmark.data.csv_loader import (  # noqa: E402
    load_benchmark_csv,
    load_long_univariate_csv,
)


class CsvLoaderNormalizationTests(unittest.TestCase):
    def test_long_format_with_metadata_is_normalized(self) -> None:
        csv_text = "\n".join(
            [
                "date,data,cols,name",
                "2024-01-02,,sensor_a,Alpha",
                "2024-01-01,1.5,sensor_a,Alpha",
                "2024-01-01,2.0,sensor_b,Beta",
                "2024-01-02,4.0,sensor_b,Beta",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "long.csv"
            csv_path.write_text(csv_text, encoding="utf-8")

            dataset = load_benchmark_csv(
                csv_path,
                schema="long",
                time_col="date",
                value_col="data",
                series_id_col="cols",
            )

        self.assertEqual(dataset.schema, "long")
        self.assertEqual(dataset.feature_names, ("sensor_a", "sensor_b"))
        self.assertEqual(dataset.values.shape, (2, 2))
        self.assertTrue(math.isnan(dataset.values[1, 0]))
        self.assertTrue(dataset.original_missing_mask[1, 0])
        self.assertFalse(dataset.benchmark_injected_missing_mask.any())
        self.assertEqual(dataset.metadata_columns, ("name",))
        self.assertEqual(
            dataset.feature_metadata.to_dict(orient="records"),
            [
                {"feature_name": "sensor_a", "name": "Alpha"},
                {"feature_name": "sensor_b", "name": "Beta"},
            ],
        )

    def test_wide_format_rejects_duplicate_timestamps(self) -> None:
        csv_text = "\n".join(
            [
                "date,feature_a,feature_b",
                "2024-01-01,1,2",
                "2024-01-01,3,4",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "wide.csv"
            csv_path.write_text(csv_text, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicated timestamps"):
                load_benchmark_csv(
                    csv_path,
                    schema="wide",
                    time_col="date",
                )

    def test_wide_format_skips_non_numeric_metadata_columns(self) -> None:
        csv_text = "\n".join(
            [
                "date,sequence,activity,sensor",
                "2024-01-01,E01,walking,1.5",
                "2024-01-02,E01,walking,2.0",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "human.csv"
            csv_path.write_text(csv_text, encoding="utf-8")
            dataset = load_benchmark_csv(csv_path, schema="wide", time_col="date")

        self.assertEqual(dataset.feature_names, ("sensor",))
        self.assertEqual(dataset.values.shape, (2, 1))
        self.assertEqual(dataset.values[:, 0].tolist(), [1.5, 2.0])

    def test_wide_format_allows_missing_time_column(self) -> None:
        csv_text = "\n".join(
            [
                "feature_a,feature_b",
                "1.0,",
                "3.0,4.0",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "physio.csv"
            csv_path.write_text(csv_text, encoding="utf-8")
            dataset = load_benchmark_csv(csv_path, schema="wide", time_col="date")

        self.assertEqual(dataset.values.shape, (2, 2))
        self.assertTrue(math.isnan(dataset.values[0, 1]))
        self.assertEqual(len(dataset.timestamps), 2)

    def test_long_univariate_loader_remains_compatible(self) -> None:
        csv_text = "\n".join(
            [
                "date,data,cols,name",
                "2024-01-02,11.0,target,Target",
                "2024-01-01,10.0,target,Target",
                "2024-01-01,20.0,other,Other",
                "2024-01-02,21.0,other,Other",
            ]
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "series.csv"
            csv_path.write_text(csv_text, encoding="utf-8")

            filtered_df, series = load_long_univariate_csv(
                csv_path=csv_path,
                time_col="date",
                value_col="data",
                series_id_col="cols",
                series_id_value="target",
            )

        self.assertEqual(filtered_df["cols"].tolist(), ["target", "target"])
        self.assertEqual(filtered_df["date"].astype(str).tolist(), ["2024-01-01", "2024-01-02"])
        self.assertEqual(series.shape, (2, 1))
        self.assertEqual(series[:, 0].tolist(), [10.0, 11.0])


if __name__ == "__main__":
    unittest.main()
