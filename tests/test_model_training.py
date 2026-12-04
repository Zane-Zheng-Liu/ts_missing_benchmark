from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.benchmark.train_forecasters import _build_tasks, _resolve_training_config
from ts_missing_benchmark.forecasting.checkpoints import resolve_checkpoint
from ts_missing_benchmark.training import IN_REPO_TRAINABLE_MODELS, train_forecaster

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ModelTrainingTests(unittest.TestCase):
    def test_formal_training_config_matches_benchmark_protocol(self) -> None:
        config = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_training.yaml").read_text(encoding="utf-8")
        )
        protocol = config["training_protocol"]
        self.assertEqual(protocol["seed"], 2026)
        self.assertEqual(protocol["horizon"], 96)
        self.assertEqual(protocol["lookbacks"], [96, 336])
        self.assertEqual(
            protocol["split"],
            {"train_ratio": 0.7, "val_ratio": 0.1, "test_ratio": 0.2},
        )
        self.assertEqual(protocol["report_metrics"], ["MSE", "MAE"])
        self.assertEqual(protocol["loss"], "MSE")
        self.assertEqual(protocol["selection_metric"], "MSE")
        self.assertEqual(protocol["training_source"], "clean")
        self.assertEqual(
            protocol["training_data_dir"],
            "dataset/forecasting/not_missing",
        )
        self.assertEqual(config["experiment_scope"]["exp_2"]["phase"], "train_clean")
        self.assertEqual(config["experiment_scope"]["exp_2"]["lookbacks"], [96, 336])
        self.assertEqual(config["experiment_scope"]["exp_1"]["phase"], "train_imputed")
        self.assertEqual(config["experiment_scope"]["exp_1"]["lookbacks"], [96])
        self.assertEqual(
            config["experiment_scope"]["exp_1"]["imputation_methods"],
            ["Linear", "KNN", "SAITS", "CSDI", "rGAIN", "BRITS", "GP-VAE"],
        )
        exp5 = config["experiment_scope"]["exp_5"]
        self.assertEqual(exp5["phase"], "train_imputed")
        self.assertEqual(exp5["lookbacks"], [96, 336])
        self.assertEqual(exp5["imputation_methods"], ["Zero"])
        self.assertEqual(exp5["missing_ratios"], [0.1, 0.3, 0.5, 0.7])
        self.assertEqual(
            exp5["model_ids"],
            [
                "dlinear",
                "patchtst",
                "itransformer",
                "timesnet",
                "timemixer",
                "softs",
                "vpnet",
                "sempo",
                "condygnet",
                "cgtfra",
                "timees",
            ],
        )
        exp4 = config["experiment_scope"]["exp_4"]
        self.assertEqual(exp4["phase"], "train_imputed")
        self.assertEqual(exp4["lookbacks"], [96, 336])
        self.assertEqual(exp4["missing_ratios"], [0.1, 0.3, 0.5, 0.7])
        self.assertEqual(exp4["missing_types"], ["subsequence_missing"])
        self.assertEqual(
            sum(len(track["model_ids"]) for track in exp4["tracks"]),
            17,
        )
        exp6 = config["experiment_scope"]["exp_6"]
        self.assertEqual(exp6["phase"], "train_imputed")
        self.assertEqual(exp6["lookbacks"], [96, 336])
        self.assertEqual(
            exp6["datasets"],
            ["PhysioNet2012", "Air_Quality", "Human_Activity"],
        )
        self.assertEqual(
            {track["source_type"] for track in exp6["tracks"]},
            {"natural_missing", "natural_missing_imputed"},
        )
        self.assertEqual(config["models"]["sempo"]["backend"], "in_repo")
        self.assertIn("sempo", IN_REPO_TRAINABLE_MODELS)
        self.assertIn("learning_rate", config["models"]["sempo"])
        self.assertIn("max_epochs", config["models"]["sempo"])
        self.assertIn("patience", config["models"]["sempo"])

    def test_condygnet_uses_shared_batch_eight(self) -> None:
        config = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_training.yaml").read_text(encoding="utf-8")
        )
        common = config["common"]
        model_config = config["models"]["condygnet"]
        self.assertEqual(int(model_config["batch_size"]), 8)
        self.assertNotIn("dataset_overrides", model_config)
        resolved = _resolve_training_config(
            common=common,
            model_config=model_config,
            base_dataset="electricity",
        )
        self.assertEqual(int(resolved["batch_size"]), 8)
        self.assertNotIn("backend", resolved)

    def test_active_models_have_training_entries(self) -> None:
        groups = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_groups.yaml").read_text(encoding="utf-8")
        )
        training = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_training.yaml").read_text(encoding="utf-8")
        )
        active = []
        for group in groups.values():
            if not isinstance(group, dict) or "models" not in group:
                continue
            for model in group["models"]:
                if str(model.get("status", "")).lower() == "active":
                    active.append(str(model["id"]))
        for model_id in active:
            self.assertIn(model_id, training["models"])
            backend = training["models"][model_id]["backend"]
            self.assertIn(backend, {"in_repo", "official"})
            if backend == "in_repo":
                self.assertIn(model_id, IN_REPO_TRAINABLE_MODELS)
                self.assertIn("learning_rate", training["models"][model_id])
                self.assertIn("max_epochs", training["models"][model_id])
                self.assertIn("patience", training["models"][model_id])

    def test_exp4_training_grid_reuses_only_exp3_ratio_point_three(self) -> None:
        config = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_training.yaml").read_text(encoding="utf-8")
        )
        groups = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_groups.yaml").read_text(encoding="utf-8")
        )
        exp3 = _build_tasks(
            config,
            groups,
            experiment_ids=["exp_3"],
            requested_models=None,
        )
        exp4 = _build_tasks(
            config,
            groups,
            experiment_ids=["exp_4"],
            requested_models=None,
        )
        self.assertEqual(len(exp4), 544)
        reused = {task for task in exp4 if task[4] == "0.3"}
        self.assertEqual(len(reused), 136)
        self.assertEqual(
            reused,
            {task for task in exp3 if task[4] == "0.3" and task[5] == "subsequence_missing"},
        )
        self.assertEqual(sum(task[4] != "0.3" for task in exp4), 408)

    def test_exp6_training_grid_covers_natural_and_saits_tracks(self) -> None:
        config = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_training.yaml").read_text(encoding="utf-8")
        )
        groups = yaml.safe_load(
            (PROJECT_ROOT / "config" / "model_groups.yaml").read_text(encoding="utf-8")
        )
        tasks = _build_tasks(
            config,
            groups,
            experiment_ids=["exp_6"],
            requested_models=None,
        )
        # 6 missing-aware + 11 selected non-missing × 3 datasets × 2 lookbacks.
        self.assertEqual(len(tasks), 102)
        aware = [task for task in tasks if task[6] == "natural_missing"]
        imputed = [task for task in tasks if task[6] == "natural_missing_imputed"]
        self.assertEqual(len(aware), 36)
        self.assertEqual(len(imputed), 66)
        self.assertTrue(all(task[3] == "" for task in aware))
        self.assertTrue(all(task[3] == "SAITS_imputation" for task in imputed))
        self.assertTrue(all(task[4] == "" for task in tasks))

    def test_dlinear_training_saves_best_checkpoint_and_manifest(self) -> None:
        rng = np.random.default_rng(2026)
        values = rng.normal(size=(160, 3)).astype(np.float64)
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest = root / "manifest.csv"
            result = train_forecaster(
                model_id="dlinear",
                values=values,
                base_dataset="synthetic",
                lookback=12,
                horizon=4,
                seed=2026,
                split={"train_ratio": 0.7, "val_ratio": 0.1, "test_ratio": 0.2},
                training={
                    "optimizer": "Adam",
                    "batch_size": 16,
                    "learning_rate": 0.001,
                    "max_epochs": 1,
                    "patience": 1,
                    "weight_decay": 0.0,
                    "gradient_clip": 1.0,
                    "min_delta": 0.0,
                },
                checkpoint_root=root / "checkpoints",
                manifest_path=manifest,
            )
            self.assertTrue(result.checkpoint_path.is_file())
            meta_path = result.checkpoint_path.with_suffix(".json")
            self.assertTrue(meta_path.is_file())
            history_path = result.checkpoint_path.with_suffix(".history.csv")
            self.assertTrue(history_path.is_file())
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertIn("epoch_history", meta)
            self.assertGreaterEqual(len(meta["epoch_history"]), 1)
            self.assertEqual(meta["epoch_history"][0]["epoch"], 1)
            frame = pd.read_csv(manifest)
            self.assertEqual(len(frame), 1)
            resolved = resolve_checkpoint(
                model_id="dlinear",
                base_dataset="synthetic",
                lookback=12,
                horizon=4,
                seed=2026,
                manifest_path=manifest,
            )
            self.assertEqual(resolved, result.checkpoint_path)

    def test_imputed_checkpoint_is_keyed_by_imputer(self) -> None:
        rng = np.random.default_rng(2026)
        values = rng.normal(size=(160, 3)).astype(np.float64)
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest = root / "manifest.csv"
            result = train_forecaster(
                model_id="dlinear",
                values=values,
                base_dataset="ETTm1",
                lookback=12,
                horizon=4,
                seed=2026,
                split={"train_ratio": 0.7, "val_ratio": 0.1, "test_ratio": 0.2},
                training={
                    "optimizer": "Adam",
                    "batch_size": 16,
                    "learning_rate": 0.001,
                    "max_epochs": 1,
                    "patience": 1,
                    "weight_decay": 0.0,
                    "gradient_clip": 1.0,
                    "min_delta": 0.0,
                },
                checkpoint_root=root / "checkpoints",
                manifest_path=manifest,
                imputation_method="Linear",
            )
            self.assertIn("Linear_imputation", str(result.checkpoint_path))
            resolved = resolve_checkpoint(
                model_id="dlinear",
                base_dataset="ETTm1",
                lookback=12,
                horizon=4,
                seed=2026,
                imputation_method="Linear",
                manifest_path=manifest,
            )
            self.assertEqual(resolved, result.checkpoint_path)
            self.assertIsNone(
                resolve_checkpoint(
                    model_id="dlinear",
                    base_dataset="ETTm1",
                    lookback=12,
                    horizon=4,
                    seed=2026,
                    imputation_method=None,
                    manifest_path=manifest,
                )
            )

    def test_multi_ratio_checkpoint_is_keyed_by_ratio(self) -> None:
        rng = np.random.default_rng(2026)
        values = rng.normal(size=(160, 3)).astype(np.float64)
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            manifest = root / "manifest.csv"
            result = train_forecaster(
                model_id="dlinear",
                values=values,
                base_dataset="ETTm1",
                lookback=12,
                horizon=4,
                seed=2026,
                split={"train_ratio": 0.7, "val_ratio": 0.1, "test_ratio": 0.2},
                training={
                    "optimizer": "Adam",
                    "batch_size": 16,
                    "learning_rate": 0.001,
                    "max_epochs": 1,
                    "patience": 1,
                    "weight_decay": 0.0,
                    "gradient_clip": 1.0,
                    "min_delta": 0.0,
                },
                checkpoint_root=root / "checkpoints",
                manifest_path=manifest,
                imputation_method="Zero",
                missing_ratio=0.5,
            )
            self.assertIn("zero_imputation", str(result.checkpoint_path))
            self.assertIn("ratio_0.5", str(result.checkpoint_path))
            resolved = resolve_checkpoint(
                model_id="dlinear",
                base_dataset="ETTm1",
                lookback=12,
                horizon=4,
                seed=2026,
                imputation_method="Zero",
                missing_ratio=0.5,
                manifest_path=manifest,
            )
            self.assertEqual(resolved, result.checkpoint_path)
            self.assertIsNone(
                resolve_checkpoint(
                    model_id="dlinear",
                    base_dataset="ETTm1",
                    lookback=12,
                    horizon=4,
                    seed=2026,
                    imputation_method="Zero",
                    missing_ratio=0.1,
                    manifest_path=manifest,
                )
            )


if __name__ == "__main__":
    unittest.main()
