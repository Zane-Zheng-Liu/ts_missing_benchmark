"""Build the standalone EXP-5 multivariate-to-single LaTeX report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "outputs" / "benchmark_results"
INPUT_PATH = RESULTS_ROOT / "exp5_ms" / "test_metrics.csv"
OUTPUT_PATH = RESULTS_ROOT / "exp5_zero_imputation_multivariate_to_single.tex"
GROUPS_PATH = REPO_ROOT / "config" / "model_groups.yaml"

MODEL_IDS = [
    "dlinear",
    "patchtst",
    "itransformer",
    "timesnet",
    "timemixer",
    "softs",
    "vpnet",
    "sempo",
]
DATASETS = [
    ("ETTm1", "ETTm1"),
    ("electricity", "Electricity"),
    ("weather", "Weather"),
    ("exchange_rate", "Exchange Rate"),
]
LOOKBACKS = [96, 336]
RATIOS = [0.1, 0.3, 0.5, 0.7]


def _display_names() -> dict[str, str]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    return {
        str(model["id"]): str(model["display_name"])
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }


def _load_results() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH)
    required = {
        "model_id",
        "dataset",
        "lookback",
        "missing_ratio",
        "target_channel",
        "target_feature",
        "mse",
        "mae",
    }
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing result columns: {sorted(missing)}")

    df = df.copy()
    for column in ("lookback", "missing_ratio", "mse", "mae"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[["lookback", "missing_ratio", "mse", "mae"]].isna().any().any():
        raise RuntimeError("EXP-5 M→S results contain non-numeric or missing metrics")

    keys = ["model_id", "dataset", "lookback", "missing_ratio"]
    duplicates = df.duplicated(keys, keep=False)
    if duplicates.any():
        raise RuntimeError(
            "EXP-5 M→S results contain duplicate task keys:\n"
            + df.loc[duplicates, keys].to_string(index=False)
        )

    expected = {
        (model, dataset, lookback, ratio)
        for model in MODEL_IDS
        for dataset, _ in DATASETS
        for lookback in LOOKBACKS
        for ratio in RATIOS
    }
    actual = set(df[keys].itertuples(index=False, name=None))
    if actual != expected:
        missing_tasks = sorted(expected - actual)
        extra_tasks = sorted(actual - expected)
        raise RuntimeError(
            f"Expected {len(expected)} tasks, got {len(actual)}; "
            f"missing={missing_tasks[:8]}, extra={extra_tasks[:8]}"
        )
    if set(df["target_feature"].astype(str)) != {"OT"}:
        raise RuntimeError(
            "Expected OT as the M→S target for every task, got "
            f"{sorted(df['target_feature'].astype(str).unique())}"
        )
    return df


def _best_second(values: pd.Series) -> tuple[float, float]:
    unique = sorted(values.astype(float).unique())
    if len(unique) < 2:
        return unique[0], unique[0]
    return unique[0], unique[1]


def _format_value(value: float, best: float, second: float) -> str:
    text = f"{value:.4f}"
    if value == best:
        return rf"\textbf{{{text}}}"
    if value == second:
        return rf"\underline{{{text}}}"
    return text


def _table_section(
    df: pd.DataFrame,
    *,
    dataset: str,
    dataset_label: str,
    lookback: int,
    names: dict[str, str],
) -> list[str]:
    subset = df[
        (df["dataset"] == dataset) & (df["lookback"] == lookback)
    ].copy()
    extrema: dict[tuple[float, str], tuple[float, float]] = {}
    for ratio in RATIOS:
        ratio_rows = subset[subset["missing_ratio"] == ratio]
        for metric in ("mse", "mae"):
            extrema[(ratio, metric)] = _best_second(ratio_rows[metric])

    rows: list[str] = []
    for model_id in MODEL_IDS:
        model_rows = subset[subset["model_id"] == model_id].set_index(
            "missing_ratio"
        )
        cells: list[str] = []
        for ratio in RATIOS:
            for metric in ("mse", "mae"):
                value = float(model_rows.loc[ratio, metric])
                best, second = extrema[(ratio, metric)]
                cells.append(_format_value(value, best, second))
        rows.append(names[model_id] + " & " + " & ".join(cells) + r" \\")

    return [
        r"\begin{landscape}",
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{Zero-imputation multivariate-to-single forecasting "
        rf"performance on {dataset_label} with lookback length {lookback}.}}",
        rf"\label{{tab:exp5_ms_{dataset.lower()}_{lookback}}}",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Model & \multicolumn{2}{c}{Missing ratio 0.1} "
        r"& \multicolumn{2}{c}{Missing ratio 0.3} "
        r"& \multicolumn{2}{c}{Missing ratio 0.5} "
        r"& \multicolumn{2}{c}{Missing ratio 0.7} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
        r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"& MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\end{landscape}",
        r"\clearpage",
    ]


def main() -> int:
    df = _load_results()
    names = _display_names()
    missing_names = sorted(set(MODEL_IDS) - set(names))
    if missing_names:
        raise RuntimeError(f"Missing model display names: {missing_names}")

    sections: list[str] = []
    for dataset, dataset_label in DATASETS:
        for lookback in LOOKBACKS:
            sections.extend(
                _table_section(
                    df,
                    dataset=dataset,
                    dataset_label=dataset_label,
                    lookback=lookback,
                    names=names,
                )
            )

    OUTPUT_PATH.write_text(
        "\n".join(
            [
                r"\documentclass[11pt]{article}",
                r"\usepackage[T1]{fontenc}",
                r"\usepackage[a4paper,margin=15mm]{geometry}",
                r"\usepackage{booktabs}",
                r"\usepackage{pdflscape}",
                r"\title{EXP-5: Zero-Imputation Multivariate-to-Single Results}",
                r"\author{}",
                r"\date{}",
                r"\begin{document}",
                r"\maketitle",
                r"\section*{Experimental setting}",
                r"Models receive all input channels and forecast the final numeric "
                r"target channel (OT). Results are reported under subsequence "
                r"missingness with zero imputation and a forecast horizon of 96. "
                r"Best and second-best results within each condition are shown in "
                r"bold and underlined, respectively.",
                *sections,
                r"\end{document}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"validated_rows={len(df)}")
    print(f"wrote={OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
