from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import pandas as pd
import yaml

from scripts.benchmark.evaluate_model import evaluate_model_runs, load_filtered_runs


@dataclass(frozen=True)
class PipelineRunConfig:
    config_path: Path
    run_list_path: Path
    model_ids: tuple[str, ...]
    output_dir: Path
    only_rq2: bool = False
    rq_ids: tuple[str, ...] = ()
    base_datasets: tuple[str, ...] = ()
    max_runs_per_model: int | None = None
    max_windows: int | None = None
    stride: int = 1
    allow_eval_repair: bool = False
    require_checkpoints: bool = False
    target_channel: int | None = None
    record_eval_history: bool = True


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_benchmark_pipeline(cfg: PipelineRunConfig) -> dict[str, object]:
    benchmark_cfg = _load_yaml(cfg.config_path)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    window_history_frames: list[pd.DataFrame] = []
    horizon_history_frames: list[pd.DataFrame] = []
    total_started = perf_counter()

    for model_id in cfg.model_ids:
        model_started = perf_counter()
        run_df = load_filtered_runs(
            run_list_path=cfg.run_list_path,
            model_id=model_id,
            only_rq2=cfg.only_rq2,
            rq_ids=list(cfg.rq_ids) if cfg.rq_ids else None,
            base_datasets=list(cfg.base_datasets) if cfg.base_datasets else None,
            max_runs=cfg.max_runs_per_model,
        )
        result_df, window_history, horizon_history = evaluate_model_runs(
            config=benchmark_cfg,
            run_df=run_df,
            model_id=model_id,
            stride=cfg.stride,
            allow_eval_repair=cfg.allow_eval_repair,
            max_windows=cfg.max_windows,
            require_checkpoints=cfg.require_checkpoints,
            target_channel=cfg.target_channel,
            record_eval_history=cfg.record_eval_history,
        )
        model_output = cfg.output_dir / f"{model_id}_results.csv"
        result_df.to_csv(model_output, index=False)
        if cfg.record_eval_history and not window_history.empty:
            window_history_frames.append(window_history)
        if cfg.record_eval_history and not horizon_history.empty:
            horizon_history_frames.append(horizon_history)

        success_df = result_df[result_df["run_status"] == "success"]
        failed_df = result_df[result_df["run_status"] == "failed"]
        summary_rows.append(
            {
                "model_id": model_id,
                "total_runs": int(len(result_df)),
                "success_runs": int(len(success_df)),
                "failed_runs": int(len(failed_df)),
                "mean_mse": float(success_df["mse"].mean()) if len(success_df) else float("nan"),
                "mean_mae": float(success_df["mae"].mean()) if len(success_df) else float("nan"),
                "elapsed_sec": round(perf_counter() - model_started, 4),
                "result_csv": str(model_output),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = cfg.output_dir / "pipeline_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    window_history_path = ""
    horizon_history_path = ""
    if cfg.record_eval_history:
        if window_history_frames:
            window_history_df = pd.concat(window_history_frames, ignore_index=True)
            window_history_path = str(cfg.output_dir / "eval_window_history.csv")
            window_history_df.to_csv(window_history_path, index=False)
        if horizon_history_frames:
            horizon_history_df = pd.concat(horizon_history_frames, ignore_index=True)
            horizon_history_path = str(cfg.output_dir / "eval_horizon_history.csv")
            horizon_history_df.to_csv(horizon_history_path, index=False)

    return {
        "output_dir": str(cfg.output_dir),
        "summary_csv": str(summary_path),
        "eval_window_history_csv": window_history_path,
        "eval_horizon_history_csv": horizon_history_path,
        "model_count": len(cfg.model_ids),
        "total_elapsed_sec": round(perf_counter() - total_started, 4),
    }
