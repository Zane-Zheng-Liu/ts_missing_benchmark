# TS-Missing-Bench

Time-series forecasting benchmark under missing historical observations.

## Project layout

Inspired by [TFB](https://github.com/decisionintelligence/TFB), adapted for missing-data forecasting:

| Directory | Role | Status |
|-----------|------|--------|
| [`ts_missing_benchmark/`](ts_missing_benchmark/) | Core benchmark package (data, missingness, imputation, forecasting, evaluation) | WIP |
| [`config/`](config/) | Benchmark YAML configs (`benchmark_missing_forecasting.yaml`, `model_groups.yaml`) | Active |
| [`scripts/`](scripts/) | CLI entry points (`run_benchmark.py`, `tools/`) | Active |
| [`data_provider/`](data_provider/) | Offline pipeline: preprocess → missing injection → batch imputation | Implemented |
| [`characteristics_extractor/`](characteristics_extractor/) | Dataset characteristic computation → `METADATA.csv` | Implemented |
| [`dataset/`](dataset/) | Raw and derived CSVs; see `dataset/forecasting/METADATA.csv` | Data |
| [`models/`](models/), [`layers/`](layers/), [`utils/`](utils/) | Placeholders for future forecasting models | Planned |
| [`outputs/`](outputs/) | Benchmark run artifacts | Generated |
| [`logs/`](logs/) | Batch job logs | Generated |
| [`tests/`](tests/) | Unit tests | |

### Data pipeline (`data_provider`)

```
dataset/forecasting/original/
        → (preprocess) → not_missing/
        → (missing/)   → preprocess_missing/without_imputation/
        → (imputation/)→ preprocess_missing/{method}_imputation/
```

See [`data_provider/README.md`](data_provider/README.md) for commands.

Benchmark experiments use `not_missing/`, `dataset_with_natural_missing/`, and
`preprocess_missing/` as runtime data sources. `original/` is kept only as
offline source/archive for preprocessing reproducibility.

### Data entry (current)

Experiments load datasets through `LocalDataSource` and `dataset/forecasting/DATA_REGISTRY.csv`.
Rebuild the registry after data changes:

```bash
python build_existing_data_registry.py
```

## Requirements

```bash
pip install -r requirements.txt
# GPU imputers (BRITS, SAITS, CSDI, GP-VAE, rGAIN):
pip install -r requirements-pytorch-cuda.txt
```

## Dataset metadata

```bash
python characteristics_extractor/build_metadata.py
```

Writes `dataset/forecasting/METADATA.csv` with frequency, length, trend, seasonality, stationarity, and related characteristics.

## Data provider — examples

From repository root:

```bash
python data_provider/missing/generate_point.py
python data_provider/imputation/Zero_imputation.py
python data_provider/imputation/GP-VAE_imputation.py --device cuda --overwrite
```

### Benchmark config & run list

Rules are defined in `config/benchmark_missing_forecasting.yaml` and `config/model_groups.yaml`.

```bash
python scripts/benchmark/sanity_check_benchmark_config.py
python scripts/benchmark/generate_run_list.py
```

Generates `outputs/benchmark_run_lists/missing_forecasting_runs.csv` without loading data or training.

### Formal training and evaluation

Training uses chronological 7:1:2 splits, seed 2026, horizon 96, validation-MSE
early stopping, and model-specific settings from `config/model_training.yaml`.

```bash
python scripts/benchmark/train_forecasters.py --experiment-ids exp_1 exp_2 --device cuda
python scripts/run_benchmark.py --data-set-name rq2 --model-name dlinear mixlinear
```

The trainer registers one checkpoint per model, dataset, lookback, horizon, and
seed in `checkpoints/forecasting_manifest.csv`. Formal evaluation requires these
checkpoints; `--allow-untrained` is available only for debugging.

## Tests

```bash
python -m pytest tests/ -q
```
