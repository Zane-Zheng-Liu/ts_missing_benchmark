# Characteristics Extractor

Compute time-series dataset characteristics for `dataset/forecasting/METADATA.csv`.

Inspired by [TFB characteristics_extractor](https://github.com/decisionintelligence/TFB/tree/master/characteristics_extractor), adapted for this project's wide-format CSV layout.

## Usage

From repository root:

```bash
python characteristics_extractor/build_metadata.py
```

Output: `dataset/forecasting/METADATA.csv`

## Columns

| Column | Description |
|--------|-------------|
| `file_name` | Dataset CSV filename |
| `source_type` | `not_missing` or `natural_missing` |
| `freq` | Sampling frequency (`hourly`, `daily`, `mins`, `weekly`, …) |
| `if_univariate` | Whether the dataset has a single variable |
| `size` | `small` / `medium` / `large` by sequence length |
| `length` | Number of time steps |
| `trend` | Whether strong trend is present (TFB threshold ≥ 0.85) |
| `seasonal` | Whether strong seasonality is present (TFB threshold ≥ 0.9) |
| `stationary` | Mean ADF p-value across variables |
| `transition` | Transition-structure score |
| `shifting` | Distribution-shift score (long-window JSD) |
| `correlation` | Cross-variable correlation score |

## Dependencies

`numpy`, `pandas`, `scipy`, `statsmodels` (see root `requirements.txt`).
