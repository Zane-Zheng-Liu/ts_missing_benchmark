# TS-Missing-Bench

Time-series forecasting benchmark under missing historical observations.

## Project layout

| Directory | Role | Status |
|-----------|------|--------|
| [`data_provider/`](data_provider/) | Offline pipeline: preprocess → missing injection → batch imputation | **Implemented** |
| [`dataset/`](dataset/) | Raw and derived CSVs (and archives); not modified by layout refactor | Data |
| [`exp/`](exp/) | Runtime benchmark v0.1 (on-the-fly missing + simple imputers + naive models) | WIP |
| [`scripts/`](scripts/) | Thin CLI wrappers | Entry points |
| [`models/`](models/), [`layers/`](layers/), [`utils/`](utils/) | Placeholders for future forecasting code | Planned |
| [`outputs/`](outputs/) | Benchmark run artifacts | Generated |
| [`logs/`](logs/) | Batch job logs (e.g. CSDI, GP-VAE) | Generated |
| [`tests/`](tests/) | Unit tests for `exp/` package | |

### Data pipeline (`data_provider`)

```
dataset/forecasting/original/
        → (preprocess) → not_missing/
        → (missing/)   → preprocess_missing/without_imputation/
        → (imputation/)→ preprocess_missing/{Method}_imputation/
```

See [`data_provider/README.md`](data_provider/README.md) for commands.

### Benchmark (`exp`)

Configs live under `exp/configs/`. Outputs go to `outputs/benchmark_runs/<schema>/<profile>/<run_id>/`.

This path is **not** yet connected to `preprocess_missing/` CSVs.

## Requirements

```bash
pip install -r requirements.txt
# GPU imputers (BRITS, SAITS, CSDI, GP-VAE, rGAIN):
pip install -r requirements-pytorch-cuda.txt
```

## Data provider — examples

From repository root:

```bash
python data_provider/missing/generate_point.py
python data_provider/imputation/Zero_imputation.py
python data_provider/imputation/GP-VAE_imputation.py --device cuda --overwrite
```

## Benchmark v0.1 — examples

```bash
python exp/run_benchmark.py --config exp/configs/benchmark_v0_1_local.yaml
# or
python scripts/run_benchmark.py --config exp/configs/benchmark_v0_1_local.yaml
```

Configs:

- `exp/configs/benchmark_v0_1_local.yaml` — quick local sanity
- `exp/configs/benchmark_v0_1_subset_quick.yaml` — fast subset check
- `exp/configs/benchmark_v0_1_subset.yaml` — local subset
- `exp/configs/benchmark_v0_1_full.yaml` — full server run

### v0.1 mandatory settings (formal runs)

- **Protocols:** `fixed_imputer_forecasting`
- **Missingness:** types `point`, `block`; ratios `0.05`–`0.30` (+ clean `0.0`); history only
- **Imputers:** `zero`, `mean`, `linear`, `forward_fill`
- **Models:** `last_value`, `history_mean`, `drift`

### Analysis / plots

```bash
python exp/tools/analyze_experiment_results.py --input outputs/benchmark_runs/benchmark_run_schema_v0.1/benchmark_subset/<run_id>/results/summary.csv
python exp/tools/plot_experiment_results.py --input outputs/benchmark_runs/benchmark_run_schema_v0.1/benchmark_subset/<run_id>/results/summary.csv
```

## Tests

```bash
python -m pytest tests/ -q
```
