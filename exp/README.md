# exp

Forecasting benchmark (schema v0.1): runtime missingness injection, simple imputers, naive models.

This layer is **not** wired to `dataset/forecasting/preprocess_missing/` yet; it uses CSV paths from `exp/configs/*.yaml`.

## Run

From repository root:

```bash
python exp/run_benchmark.py --config exp/configs/benchmark_v0_1_local.yaml
```

Legacy shortcut:

```bash
python scripts/run_benchmark.py --config exp/configs/benchmark_v0_1_local.yaml
```
