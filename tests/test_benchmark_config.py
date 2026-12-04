from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.benchmark.generate_run_list import (  # noqa: E402
    expand_benchmark_config,
    load_yaml,
    summarize_runs,
)
from scripts.benchmark.sanity_check_benchmark_config import (  # noqa: E402
    check_benchmark_config,
)


class BenchmarkConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_yaml(PROJECT_ROOT / "config" / "benchmark_missing_forecasting.yaml")
        cls.model_groups = load_yaml(PROJECT_ROOT / "config" / "model_groups.yaml")
        cls.runs = expand_benchmark_config(cls.config, cls.model_groups)
        cls.summary = summarize_runs(cls.runs)

    def test_sanity_check_passes(self) -> None:
        errors = check_benchmark_config(self.config, self.model_groups)
        self.assertEqual(errors, [])

    def test_global_settings(self) -> None:
        benchmark = self.config["benchmark"]
        self.assertEqual(benchmark["forecast_length"], 96)
        self.assertEqual(benchmark["seed"], 2026)
        self.assertFalse(benchmark["multi_seed"])
        split = self.config["split"]
        self.assertEqual(split["train_ratio"], 0.7)
        self.assertEqual(split["val_ratio"], 0.1)
        self.assertEqual(split["test_ratio"], 0.2)

    def test_run_counts(self) -> None:
        # Counts include ConDyGNet/CGTFra/TimeES in the selected non-missing subset.
        self.assertEqual(self.summary["exp_1"], 210)
        self.assertEqual(self.summary["exp_2"], 168)
        self.assertEqual(self.summary["exp_3"], 544)
        self.assertEqual(self.summary["exp_4"], 544)
        self.assertEqual(self.summary["exp_5"], 352)
        self.assertEqual(self.summary["exp_6"], 102)
        self.assertEqual(self.summary["total"], 1920)

    def test_unresolved_experiments_are_not_generated(self) -> None:
        non_missing_runs = {
            run["research_question"]
            for run in self.runs
            if run["model_group"] == "non_missing_forecasting_models"
        }
        # EXP-6 non-missing track is unlocked when natural_missing_imputation_ready=true.
        self.assertEqual(
            non_missing_runs, {"exp_1", "exp_2", "exp_3", "exp_4", "exp_5", "exp_6"}
        )

    def test_model_groups_match_selected_baselines(self) -> None:
        aware = self.model_groups["missing_aware_forecasting_models"]["models"]
        non_missing = self.model_groups["non_missing_forecasting_models"]["models"]
        self.assertEqual(len(aware), 6)
        self.assertEqual(len(non_missing), 15)
        self.assertIn("s4m", {model["id"] for model in aware})
        self.assertTrue(
            {"mixlinear", "sempo", "condygnet", "cgtfra", "timees"}
            <= {model["id"] for model in non_missing}
        )

    def test_integrated_baseline_run_counts(self) -> None:
        counts = {
            model_id: sum(run["model_id"] == model_id for run in self.runs)
            for model_id in ("s4m", "mixlinear", "sempo")
        }
        # s4m: exp2(8)+exp3(32)+exp4(32)+exp6(6)=78
        # mixlinear: exp1(14)+exp2(8)=22
        # sempo: exp1(14)+exp2(8)+exp3(32)+exp4(32)+exp5(32)+exp6(6)=124
        self.assertEqual(counts, {"s4m": 78, "mixlinear": 22, "sempo": 124})

    def test_best_imputation_unlocks_dependent_runs(self) -> None:
        config = copy.deepcopy(self.config)
        config["workflow"]["exp_1_completed"] = True
        config["workflow"]["best_imputation_method"] = "Linear"
        config["workflow"]["natural_missing_imputation_ready"] = False
        runs = expand_benchmark_config(config, self.model_groups)
        summary = summarize_runs(runs)
        self.assertEqual(summary["exp_3"], 544)
        self.assertEqual(summary["exp_4"], 544)
        self.assertEqual(summary["exp_6"], 36)
        self.assertTrue(
            all(
                run["imputation_method"] == "Linear"
                for run in runs
                if run["research_question"] in {"exp_3", "exp_4"}
                and run["model_group"] == "non_missing_forecasting_models"
            )
        )

    def test_exp3_uses_saits_and_without_imputation_registry(self) -> None:
        exp3 = [run for run in self.runs if run["research_question"] == "exp_3"]
        non = [
            run
            for run in exp3
            if run["model_group"] == "non_missing_forecasting_models"
        ]
        aware = [
            run
            for run in exp3
            if run["model_group"] == "missing_aware_forecasting_models"
        ]
        self.assertEqual(len(non), 352)
        self.assertEqual(len(aware), 192)
        self.assertTrue(all(run["imputation_method"] == "SAITS" for run in non))
        self.assertTrue(
            all(run["registry_imputation_method"] == "SAITS_imputation" for run in non)
        )
        self.assertTrue(all(run["imputation_method"] == "none" for run in aware))
        self.assertTrue(
            all(run["registry_imputation_method"] == "without_imputation" for run in aware)
        )

    def test_exp4_grid_and_exp3_reuse_overlap(self) -> None:
        exp3 = [run for run in self.runs if run["research_question"] == "exp_3"]
        exp4 = [run for run in self.runs if run["research_question"] == "exp_4"]
        self.assertEqual(len(exp4), 544)
        self.assertEqual(
            {float(run["missing_ratio"]) for run in exp4},
            {0.1, 0.3, 0.5, 0.7},
        )
        self.assertEqual(
            {run["missing_scenario"] for run in exp4},
            {"Subsequence/Block Missing"},
        )

        def reuse_key(run: dict) -> tuple:
            return (
                run["model_id"],
                run["base_dataset"],
                float(run["missing_ratio"]),
                int(run["lookback"]),
                run["registry_missing_type"],
                run["registry_imputation_method"],
            )

        exp3_reuse = {
            reuse_key(run)
            for run in exp3
            if run["missing_scenario"] == "Subsequence/Block Missing"
        }
        exp4_reuse = {
            reuse_key(run)
            for run in exp4
            if float(run["missing_ratio"]) == 0.3
        }
        self.assertEqual(len(exp4_reuse), 136)
        self.assertEqual(exp4_reuse, exp3_reuse)
        self.assertEqual(
            sum(float(run["missing_ratio"]) != 0.3 for run in exp4),
            408,
        )

    def test_natural_non_missing_runs_require_preprocessed_variants(self) -> None:
        config = copy.deepcopy(self.config)
        config["workflow"]["exp_1_completed"] = True
        config["workflow"]["best_imputation_method"] = "Linear"
        config["workflow"]["natural_missing_imputation_ready"] = True
        runs = expand_benchmark_config(config, self.model_groups)
        summary = summarize_runs(runs)
        self.assertEqual(summary["exp_6"], 102)
        self.assertEqual(summary["total"], 1920)


if __name__ == "__main__":
    unittest.main()
