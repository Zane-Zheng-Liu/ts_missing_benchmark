# data_provider

Offline pipeline for forecasting datasets under `dataset/forecasting/`.

## Layout

| Stage | Scripts | Input → Output |
|-------|---------|----------------|
| Preprocess | `preprocess/` | `original/` → `not_missing/` (and optional `aligned/`) |
| Missing | `missing/` | `not_missing/` → `preprocess_missing/without_imputation/` |
| Imputation | `imputation/` | `without_imputation/` → `preprocess_missing/{Method}_imputation/` |

Run commands from the **repository root**.

Dataset indexes (alongside CSV data):

- `dataset/forecasting/METADATA.csv` — base dataset characteristics (16 rows)
- `dataset/forecasting/DATA_REGISTRY.csv` — all CSV variants with `file_path` (rebuild via `build_existing_data_registry.py`)

## Examples

```bash
# Point missing (MCAR)
python data_provider/missing/generate_point.py

# Zero imputation (all CSVs)
python data_provider/imputation/Zero_imputation.py

# GP-VAE on GPU
python data_provider/imputation/GP-VAE_imputation.py --device cuda --overwrite
```
