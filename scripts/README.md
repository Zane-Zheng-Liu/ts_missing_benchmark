# scripts

Thin entry points. Core logic lives in `data_provider/` and `exp/`.

| Script | Delegates to |
|--------|----------------|
| `run_benchmark.py` | `exp/run_benchmark.py` |
| `data/imputation/*.ps1` | (optional wrappers) `data_provider/imputation/` |
