# Scripts

CLI entry points for TS-Missing-Bench.

| Script | Purpose |
|--------|---------|
| `benchmark/generate_run_list.py` | Expand benchmark YAML into run list CSV/JSONL (`--rq-ids exp_1` for EXP-1 only) |
| `benchmark/sanity_check_benchmark_config.py` | Validate benchmark config rules |
| `benchmark/evaluate_model.py` | Evaluate run-list rows; MSE/MAE vs clean `not_missing` ground truth |
| `benchmark/run_pipeline.py` | Model-major pipeline over run-list rows (per-model results + summary) |
| `benchmark/train_forecasters.py` | Train checkpoints: `--experiment-ids exp_2` (clean), `exp_1` (imputed), or `exp_5` (Zero control) |
| `benchmark/train_s4m.py` | Train S4M via the official WINTERWEEL/S4M script |
| `benchmark/report_training_progress.py` | Summarize training checkpoint progress (`exp_2` and/or `exp_1`) |
| `run_benchmark.py` | Server-facing unified CLI entry (build data/model/eval/report config and run pipeline) |
| `tools/analyze_experiment_results.py` | Robustness tables from `summary.csv` |
| `tools/plot_experiment_results.py` | Plots from summary results |
| `tools/run_sanity_check.py` | Synthetic end-to-end sanity check |
| `tools/run_real_data_sanity.py` | Real-CSV sanity check |

Core library code lives in `ts_missing_benchmark/`; offline data preparation in `data_provider/`.
