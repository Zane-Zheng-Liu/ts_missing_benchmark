"""Build imputation-accuracy LaTeX tables for EXP-4 block-missing variants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FORECASTING_DIR = REPO_ROOT / "dataset" / "forecasting"
OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark_results"
REGISTRY_PATH = FORECASTING_DIR / "DATA_REGISTRY.csv"

DATASETS = [
    ("ETTm1", "ETTm1"),
    ("electricity", "Electricity"),
    ("weather", "Weather"),
    ("exchange_rate", "Exchange Rate"),
]
RATIOS = [0.1, 0.3, 0.5, 0.7]
MISSING_TYPE = "subsequence_missing"
TRAIN_RATIO = 0.7

TABLE1_METHODS = [
    ("SAITS_imputation", "SAITS"),
    ("zero_imputation", "Zero"),
]
ALL_METHODS = [
    ("Mean_imputation", "Mean"),
    ("Ffill_imputation", "Forward fill"),
    ("Linear_imputation", "Linear"),
    ("KNN_imputation", "KNN"),
    ("MICE_imputation", "MICE"),
    ("MF_imputation", "MF"),
    ("BRITS_imputation", "BRITS"),
    ("rGAIN_imputation", "rGAIN"),
    ("GP-VAE_imputation", "GP-VAE"),
    ("CSDI_imputation", "CSDI"),
    ("SAITS_imputation", "SAITS"),
    ("zero_imputation", "Zero"),
]


def _load_values(path: Path) -> np.ndarray:
    frame = pd.read_csv(path)
    frame.columns = frame.columns.astype(str).str.strip()
    time_col = "date" if "date" in frame.columns else frame.columns[0]
    values = (
        frame.drop(columns=[time_col])
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )
    if values.ndim != 2 or values.size == 0:
        raise ValueError(f"No numeric values in {path}")
    return values


def _normalize_with_train_stats(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (values - mean) / std


def _train_stats(clean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_end = max(1, int(len(clean) * TRAIN_RATIO))
    train = clean[:train_end]
    mean = np.nanmean(train, axis=0, keepdims=True)
    std = np.nanstd(train, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0)
    return mean, std


def _missing_metrics(
    imputed: np.ndarray,
    clean: np.ndarray,
    missing: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[float, float]:
    if imputed.shape != clean.shape:
        raise ValueError(f"Shape mismatch: imputed={imputed.shape}, clean={clean.shape}")
    clean_z = _normalize_with_train_stats(clean, mean, std)
    imputed_z = _normalize_with_train_stats(imputed, mean, std)
    target = clean_z[missing]
    pred = imputed_z[missing]
    valid = np.isfinite(target) & np.isfinite(pred)
    if not np.any(valid):
        return float("nan"), float("nan")
    error = pred[valid] - target[valid]
    return float(np.mean(error**2)), float(np.mean(np.abs(error)))


def _resolve_path(registry: pd.DataFrame, dataset: str, method: str, ratio: float) -> Path:
    matches = registry[
        (registry["base_dataset"] == dataset)
        & (registry["source_type"] == "preprocess_missing")
        & (registry["missing_type"] == MISSING_TYPE)
        & (registry["imputation_method"] == method)
        & np.isclose(registry["missing_ratio"], ratio)
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 registry row for {dataset}/{method}/ratio={ratio}, got {len(matches)}"
        )
    path = REPO_ROOT / str(matches.iloc[0]["file_path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _compute_metrics() -> pd.DataFrame:
    registry = pd.read_csv(REGISTRY_PATH)
    registry["missing_ratio"] = pd.to_numeric(registry["missing_ratio"], errors="coerce")
    rows: list[dict[str, object]] = []
    methods = list(dict.fromkeys([*TABLE1_METHODS, *ALL_METHODS]))
    for dataset, dataset_label in DATASETS:
        clean = _load_values(FORECASTING_DIR / "not_missing" / f"{dataset}.csv")
        mean, std = _train_stats(clean)
        for ratio in RATIOS:
            mask_path = _resolve_path(registry, dataset, "without_imputation", ratio)
            mask_values = _load_values(mask_path)
            if mask_values.shape != clean.shape:
                raise ValueError(
                    f"Mask shape mismatch for {dataset} ratio {ratio}: "
                    f"{mask_values.shape} vs {clean.shape}"
                )
            missing = ~np.isfinite(mask_values)
            if not np.any(missing):
                raise RuntimeError(f"No missing entries in {mask_path}")
            for method, display in methods:
                imputed = _load_values(_resolve_path(registry, dataset, method, ratio))
                mse, mae = _missing_metrics(imputed, clean, missing, mean, std)
                rows.append(
                    {
                        "base_dataset": dataset,
                        "dataset_label": dataset_label,
                        "imputation_method": method,
                        "imputer": display,
                        "missing_ratio": ratio,
                        "mse": mse,
                        "mae": mae,
                    }
                )
                print(
                    f"{dataset_label:14s} {display:12s} r={ratio:g} "
                    f"mse={mse:.6f} mae={mae:.6f}",
                    flush=True,
                )
    return pd.DataFrame(rows)


def _best_second(values: pd.Series) -> tuple[float, float]:
    unique = sorted(float(v) for v in values if np.isfinite(v))
    if not unique:
        return float("nan"), float("nan")
    return unique[0], unique[min(1, len(unique) - 1)]


def _latex_value(value: float, best: float | None = None, second: float | None = None) -> str:
    if not np.isfinite(value):
        return "--"
    if value >= 100 or value < 0.01:
        text = f"{value:.3e}"
    else:
        text = f"{value:.4f}"
    if best is not None and np.isfinite(best) and np.isclose(value, best, rtol=1e-9, atol=0.0):
        return rf"\textbf{{{text}}}"
    if second is not None and np.isfinite(second) and np.isclose(value, second, rtol=1e-9, atol=0.0):
        return rf"\underline{{{text}}}"
    return text


def _write_table1(df: pd.DataFrame) -> list[str]:
    subset = df[df["imputation_method"].isin([method for method, _ in TABLE1_METHODS])].copy()
    extrema: dict[tuple[str, float, str], tuple[float, float]] = {}
    for dataset, _ in DATASETS:
        for ratio in RATIOS:
            ratio_rows = subset[
                (subset["base_dataset"] == dataset) & (subset["missing_ratio"] == ratio)
            ]
            for metric in ("mse", "mae"):
                extrema[(dataset, ratio, metric)] = _best_second(ratio_rows[metric])

    rows: list[str] = []
    for dataset, dataset_label in DATASETS:
        for method, display in TABLE1_METHODS:
            cells: list[str] = []
            for ratio in RATIOS:
                hit = subset[
                    (subset["base_dataset"] == dataset)
                    & (subset["imputation_method"] == method)
                    & (subset["missing_ratio"] == ratio)
                ].iloc[0]
                for metric in ("mse", "mae"):
                    best, second = extrema[(dataset, ratio, metric)]
                    cells.append(_latex_value(float(hit[metric]), best, second))
            rows.append(f"{dataset_label} & {display} & " + " & ".join(cells) + r" \\")

    header = " & ".join(rf"\multicolumn{{2}}{{c}}{{Ratio {ratio:g}}}" for ratio in RATIOS)
    metric_header = " & ".join(["MSE & MAE"] * 4)
    cmidrules = "".join(
        rf"\cmidrule(lr){{{start}-{start + 1}}}" for start in range(3, 11, 2)
    )
    return [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Imputation accuracy of SAITS and zero fill under subsequence/block "
        r"missingness. Errors are computed only on originally missing entries, after "
        r"z-score normalization with training-split statistics from the complete series. "
        r"Bold and underlined entries denote the better result within each dataset and ratio.}",
        r"\label{tab:imputation_accuracy_saits_zero}",
        r"\small",
        r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Dataset & Imputer & " + header + r" \\",
        cmidrules,
        r" &  & " + metric_header + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]


def _write_table2(df: pd.DataFrame) -> list[str]:
    extrema: dict[tuple[str, float, str], tuple[float, float]] = {}
    for dataset, _ in DATASETS:
        for ratio in RATIOS:
            rows = df[(df["base_dataset"] == dataset) & (df["missing_ratio"] == ratio)]
            for metric in ("mse", "mae"):
                extrema[(dataset, ratio, metric)] = _best_second(rows[metric])

    body: list[str] = []
    for method, display in ALL_METHODS:
        cells: list[str] = []
        for dataset, _ in DATASETS:
            for ratio in RATIOS:
                hit = df[
                    (df["base_dataset"] == dataset)
                    & (df["imputation_method"] == method)
                    & (df["missing_ratio"] == ratio)
                ].iloc[0]
                for metric in ("mse", "mae"):
                    best, second = extrema[(dataset, ratio, metric)]
                    cells.append(_latex_value(float(hit[metric]), best, second))
        body.append(display + " & " + " & ".join(cells) + r" \\")

    dataset_header = " & ".join(
        rf"\multicolumn{{8}}{{c}}{{{label}}}" for _, label in DATASETS
    )
    ratio_header = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{ratio:g}}}"
        for _ in DATASETS
        for ratio in RATIOS
    )
    metric_header = " & ".join(["MSE & MAE"] * 16)
    return [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{Imputation accuracy of all available imputers under subsequence/block "
        r"missingness on the EXP-4 datasets. Errors are computed only on originally "
        r"missing entries, after z-score normalization with training-split statistics "
        r"from the complete series. Bold and underlined entries denote the best and "
        r"second-best result in each condition.}",
        r"\label{tab:imputation_accuracy_all_methods}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr}",
        r"\toprule",
        "Imputer & " + dataset_header + r" \\",
        r"\cmidrule(lr){2-9}\cmidrule(lr){10-17}\cmidrule(lr){18-25}\cmidrule(lr){26-33}",
        " & " + ratio_header + r" \\",
        " & " + metric_header + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = _compute_metrics()
    if metrics[["mse", "mae"]].isna().any().any():
        raise RuntimeError("Imputation metrics contain NaN")
    csv_path = OUTPUT_DIR / "imputation_accuracy_block_missing.csv"
    metrics.to_csv(csv_path, index=False)

    tex = "\n".join(
        [
            r"\documentclass[9pt]{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[a3paper,landscape,margin=10mm]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{array}",
            r"\title{Imputation Accuracy under Subsequence/Block Missingness}",
            r"\author{}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\section*{Experimental setting}",
            r"The missing scenario is subsequence/block missingness. The four EXP-4 "
            r"datasets are ETTm1, Electricity, Weather, and Exchange Rate. Each imputed "
            r"CSV is compared with the original complete series on the originally missing "
            r"entries only. Values are z-score normalized with the training-split (first "
            r"70\%) mean and standard deviation of the complete series, matching the "
            r"forecasting protocol. Lower MSE/MAE is better.",
            *_write_table1(metrics),
            *_write_table2(metrics),
            r"\end{document}",
            "",
        ]
    )
    tex_path = OUTPUT_DIR / "imputation_accuracy_block_missing.tex"
    tex_path.write_text(tex, encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
