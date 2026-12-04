"""Build EXP-5 zero-imputation tables and missing-ratio line figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "outputs" / "benchmark_results"
EXP2_DIR = RESULTS_ROOT / "exp2"
EXP5_DIR = RESULTS_ROOT / "exp5"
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
    "condygnet",
    "cgtfra",
    "timees",
]
DATASETS = [
    ("ETTm1", "ETTm1"),
    ("electricity", "Electricity"),
    ("weather", "Weather"),
    ("exchange_rate", "Exchange Rate"),
]
LOOKBACKS = [96, 336]
RATIOS = [0.0, 0.1, 0.3, 0.5, 0.7]
COLORS = [
    "#4C78A8",
    "#F58518",
    "#E45756",
    "#72B7B2",
    "#54A24B",
    "#EECA3B",
    "#B279A2",
    "#9D755D",
    "#499894",
    "#FF9DA6",
    "#86BCB6",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "8", "p"]


def _display_names() -> dict[str, str]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    return {
        model["id"]: model["display_name"]
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }


def _load_results() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for model_id in MODEL_IDS:
        clean = pd.read_csv(EXP2_DIR / f"{model_id}_results.csv")
        clean["missing_ratio"] = 0.0
        zero = pd.read_csv(EXP5_DIR / f"{model_id}_results.csv")
        if len(clean) != 8 or len(zero) != 32:
            raise RuntimeError(
                f"{model_id}: expected 8 EXP-2 and 32 EXP-5 rows, "
                f"got {len(clean)} and {len(zero)}"
            )
        frames.extend([clean, zero])

    df = pd.concat(frames, ignore_index=True)
    df["mse"] = pd.to_numeric(df["mse"], errors="coerce")
    df["mae"] = pd.to_numeric(df["mae"], errors="coerce")
    failed = df[
        (df["run_status"] != "success")
        | df["mse"].isna()
        | df["mae"].isna()
    ]
    if not failed.empty:
        raise RuntimeError(
            f"EXP-2/EXP-5 contains {len(failed)} failed or incomplete rows"
        )
    expected = len(MODEL_IDS) * len(DATASETS) * len(LOOKBACKS) * len(RATIOS)
    if len(df) != expected:
        raise RuntimeError(f"Expected {expected} combined rows, got {len(df)}")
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
        (df["base_dataset"] == dataset) & (df["lookback"] == lookback)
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
        rf"\caption{{Clean and zero-imputation forecasting performance on "
        rf"{dataset_label} with lookback length {lookback}.}}",
        rf"\label{{tab:exp5_{dataset.lower()}_{lookback}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Model & \multicolumn{2}{c}{Clean} "
        r"& \multicolumn{2}{c}{Zero, 0.1} "
        r"& \multicolumn{2}{c}{Zero, 0.3} "
        r"& \multicolumn{2}{c}{Zero, 0.5} "
        r"& \multicolumn{2}{c}{Zero, 0.7} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
        r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"& MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\end{landscape}",
        r"\clearpage",
    ]


def _write_table(df: pd.DataFrame, names: dict[str, str]) -> Path:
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

    path = EXP5_DIR / "exp5_zero_imputation_table.tex"
    path.write_text(
        "\n".join(
            [
                r"\documentclass[11pt]{article}",
                r"\usepackage[T1]{fontenc}",
                r"\usepackage[a4paper,margin=15mm]{geometry}",
                r"\usepackage{booktabs}",
                r"\usepackage{pdflscape}",
                r"\title{EXP-5: Zero-Imputation Forecasting Results}",
                r"\author{}",
                r"\date{}",
                r"\begin{document}",
                r"\maketitle",
                r"\section*{Experimental setting}",
                r"EXP-2 clean-data results are reported alongside EXP-5 zero-imputation "
                r"results under subsequence missingness. The forecast horizon is 96. "
                r"Best and second-best results within each condition are shown in bold "
                r"and underlined, respectively.",
                *sections,
                r"\end{document}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _write_aggregate_comparison_table(
    df: pd.DataFrame,
    names: dict[str, str],
) -> Path:
    summary = (
        df.groupby(["model_id", "missing_ratio"])[["mse", "mae"]]
        .mean()
        .sort_index()
    )
    extrema: dict[tuple[float, str], tuple[float, float]] = {}
    for ratio in RATIOS:
        for metric in ("mse", "mae"):
            extrema[(ratio, metric)] = _best_second(
                summary.xs(ratio, level="missing_ratio")[metric]
            )

    rows: list[str] = []
    for model_id in MODEL_IDS:
        cells: list[str] = []
        for ratio in RATIOS:
            for metric in ("mse", "mae"):
                value = float(summary.loc[(model_id, ratio), metric])
                best, second = extrema[(ratio, metric)]
                cells.append(_format_value(value, best, second))
        rows.append(names[model_id] + " & " + " & ".join(cells) + r" \\")

    path = RESULTS_ROOT / "exp2_exp5_model_comparison.tex"
    path.write_text(
        "\n".join(
            [
                r"\documentclass[11pt]{article}",
                r"\usepackage[T1]{fontenc}",
                r"\usepackage[a4paper,margin=15mm]{geometry}",
                r"\usepackage{booktabs}",
                r"\usepackage{pdflscape}",
                r"\title{EXP-2 and EXP-5 Model Comparison}",
                r"\author{}",
                r"\date{}",
                r"\begin{document}",
                r"\maketitle",
                r"\begin{landscape}",
                r"\begin{table}[p]",
                r"\centering",
                r"\caption{Clean-data and zero-imputation forecasting performance. "
                r"Each value is the arithmetic mean over ETTm1, Electricity, Weather, "
                r"Exchange Rate, and lookback lengths 96 and 336. Best and second-best "
                r"results are shown in bold and underlined, respectively.}",
                r"\label{tab:exp2_exp5_model_comparison}",
                r"\small",
                r"\setlength{\tabcolsep}{3.8pt}",
                r"\begin{tabular}{lcccccccccc}",
                r"\toprule",
                r"Model & \multicolumn{2}{c}{Clean (EXP-2)} "
                r"& \multicolumn{2}{c}{Zero, 0.1} "
                r"& \multicolumn{2}{c}{Zero, 0.3} "
                r"& \multicolumn{2}{c}{Zero, 0.5} "
                r"& \multicolumn{2}{c}{Zero, 0.7} \\",
                r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
                r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
                r"& MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\",
                r"\midrule",
                *rows,
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                r"\end{landscape}",
                r"\end{document}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _plot_metric(
    df: pd.DataFrame,
    names: dict[str, str],
    metric: str,
) -> tuple[Path, Path]:
    summary = (
        df.groupby(["base_dataset", "model_id", "missing_ratio"])[metric]
        .mean()
        .reset_index()
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), constrained_layout=True)
    for axis, (dataset, label) in zip(axes.flat, DATASETS):
        dataset_rows = summary[summary["base_dataset"] == dataset]
        for index, model_id in enumerate(MODEL_IDS):
            model_rows = (
                dataset_rows[dataset_rows["model_id"] == model_id]
                .set_index("missing_ratio")
                .reindex(RATIOS)
            )
            axis.plot(
                RATIOS,
                model_rows[metric],
                color=COLORS[index],
                marker=MARKERS[index],
                linewidth=1.45,
                markersize=4.8,
                label=names[model_id],
            )
        axis.set_title(label)
        axis.set_xticks(RATIOS, ["Clean", "0.1", "0.3", "0.5", "0.7"])
        axis.set_xlabel("Missing ratio")
        axis.set_ylabel(metric.upper() + (" (log scale)" if metric == "mse" else ""))
        if metric == "mse":
            axis.set_yscale("log")
        axis.grid(True, which="major", color="0.84", linewidth=0.65)
        axis.grid(True, which="minor", color="0.92", linewidth=0.4)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=4,
        frameon=False,
    )
    png = RESULTS_ROOT / f"exp5_zero_imputation_{metric}.png"
    pdf = RESULTS_ROOT / f"exp5_zero_imputation_{metric}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return png, pdf


def _plot_four_dataset_average(
    df: pd.DataFrame,
    names: dict[str, str],
) -> tuple[Path, Path]:
    summary = (
        df.groupby(["model_id", "missing_ratio"])[["mse", "mae"]]
        .mean()
        .reset_index()
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), constrained_layout=True)
    for axis, metric in zip(axes, ("mse", "mae")):
        for index, model_id in enumerate(MODEL_IDS):
            model_rows = (
                summary[summary["model_id"] == model_id]
                .set_index("missing_ratio")
                .reindex(RATIOS)
            )
            axis.plot(
                RATIOS,
                model_rows[metric],
                color=COLORS[index],
                marker=MARKERS[index],
                linewidth=1.55,
                markersize=5.0,
                label=names[model_id],
            )
        axis.set_xticks(RATIOS, ["Clean", "0.1", "0.3", "0.5", "0.7"])
        axis.set_xlabel("Missing ratio")
        axis.set_ylabel(metric.upper() + (" (log scale)" if metric == "mse" else ""))
        axis.set_title(
            f"Mean {metric.upper()} across four datasets and two lookbacks"
        )
        if metric == "mse":
            axis.set_yscale("log")
        axis.grid(True, which="major", color="0.84", linewidth=0.65)
        axis.grid(True, which="minor", color="0.92", linewidth=0.4)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=4,
        frameon=False,
    )
    png = RESULTS_ROOT / "exp5_zero_imputation_four_dataset_average.png"
    pdf = RESULTS_ROOT / "exp5_zero_imputation_four_dataset_average.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return png, pdf


def main() -> int:
    names = _display_names()
    df = _load_results()
    table = _write_table(df, names)
    aggregate_table = _write_aggregate_comparison_table(df, names)
    mse_png, mse_pdf = _plot_metric(df, names, "mse")
    mae_png, mae_pdf = _plot_metric(df, names, "mae")
    average_png, average_pdf = _plot_four_dataset_average(df, names)
    for path in (
        table,
        aggregate_table,
        mse_png,
        mse_pdf,
        mae_png,
        mae_pdf,
        average_png,
        average_pdf,
    ):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
