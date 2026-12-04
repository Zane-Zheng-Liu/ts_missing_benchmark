"""Build publication tables and figures for EXP-3 and EXP-3/EXP-5 comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "outputs" / "benchmark_results"
EXP3_DIR = RESULTS_ROOT / "exp3"
EXP5_DIR = RESULTS_ROOT / "exp5"
OUTPUT_DIR = EXP3_DIR
GROUPS_PATH = REPO_ROOT / "config" / "model_groups.yaml"

DATASETS = [
    ("ETTm1", "ETTm1"),
    ("electricity", "Electricity"),
    ("weather", "Weather"),
    ("exchange_rate", "Exchange Rate"),
]
SCENARIOS = [
    ("Point Missing", "Point"),
    ("Row Missing", "Row"),
    ("Subsequence/Block Missing", "Block"),
    ("Irregular Missing", "Irregular"),
]
LOOKBACKS = [96, 336]
AWARE_MODELS = [
    "channel_tokenformer",
    "astg",
    "moses",
    "timeperceiver",
    "ode_rnn",
    "s4m",
]
NON_MISSING_MODELS = [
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
ALL_EXP3_MODELS = AWARE_MODELS + NON_MISSING_MODELS


def _display_names() -> dict[str, str]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    return {
        model["id"]: model["display_name"]
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }


def _load_model_results(directory: Path, model_ids: list[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    problems: list[str] = []
    for model_id in model_ids:
        path = directory / f"{model_id}_results.csv"
        if not path.is_file():
            problems.append(f"{model_id}: missing {path}")
            continue
        frame = pd.read_csv(path)
        frame["mse"] = pd.to_numeric(frame["mse"], errors="coerce")
        frame["mae"] = pd.to_numeric(frame["mae"], errors="coerce")
        failed = int((frame["run_status"] != "success").sum())
        missing_metrics = int(frame[["mse", "mae"]].isna().sum().sum())
        if len(frame) != 32 or failed or missing_metrics:
            problems.append(
                f"{model_id}: rows={len(frame)}, failed={failed}, "
                f"missing_metrics={missing_metrics}"
            )
        frames.append(frame)
    if problems:
        raise RuntimeError("Incomplete result data:\n  - " + "\n  - ".join(problems))
    return pd.concat(frames, ignore_index=True)


def _load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    exp3 = _load_model_results(EXP3_DIR, ALL_EXP3_MODELS)
    exp5 = _load_model_results(EXP5_DIR, NON_MISSING_MODELS)

    exp3 = exp3[
        (exp3["missing_ratio"].astype(float) == 0.3)
        & exp3["base_dataset"].isin([dataset for dataset, _ in DATASETS])
        & exp3["missing_scenario"].isin([scenario for scenario, _ in SCENARIOS])
        & exp3["lookback"].isin(LOOKBACKS)
    ].copy()
    expected_exp3 = len(ALL_EXP3_MODELS) * len(DATASETS) * len(SCENARIOS) * len(LOOKBACKS)
    if len(exp3) != expected_exp3:
        raise RuntimeError(f"Expected {expected_exp3} EXP-3 rows, got {len(exp3)}")

    exp5 = exp5[
        (exp5["missing_ratio"].astype(float) == 0.3)
        & (exp5["missing_scenario"] == "Subsequence/Block Missing")
        & exp5["base_dataset"].isin([dataset for dataset, _ in DATASETS])
        & exp5["lookback"].isin(LOOKBACKS)
    ].copy()
    expected_exp5 = len(NON_MISSING_MODELS) * len(DATASETS) * len(LOOKBACKS)
    if len(exp5) != expected_exp5:
        raise RuntimeError(f"Expected {expected_exp5} EXP-5 ratio-0.3 rows, got {len(exp5)}")

    exp3["family"] = np.where(
        exp3["model_id"].isin(AWARE_MODELS), "Missing-aware", "Non-missing-aware"
    )
    exp3["input_strategy"] = np.where(
        exp3["model_id"].isin(AWARE_MODELS), "Direct missing input", "SAITS"
    )
    exp5["family"] = "Non-missing-aware"
    exp5["input_strategy"] = "Zero imputation"
    return exp3, exp5


def _best_second(values: pd.Series) -> tuple[float, float]:
    unique = sorted(values.astype(float).unique())
    return unique[0], unique[min(1, len(unique) - 1)]


def _latex_value(value: float, best: float, second: float) -> str:
    text = f"{value:.4f}"
    if np.isclose(value, best):
        return rf"\textbf{{{text}}}"
    if np.isclose(value, second):
        return rf"\underline{{{text}}}"
    return text


def _tex_document(title: str, setting: str, sections: list[str]) -> str:
    return "\n".join(
        [
            r"\documentclass[9pt]{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[a3paper,landscape,margin=10mm]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{array}",
            rf"\title{{{title}}}",
            r"\author{}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\section*{Experimental setting}",
            setting,
            *sections,
            r"\end{document}",
            "",
        ]
    )


def _exp3_table_for_lookback(
    exp3: pd.DataFrame, lookback: int, names: dict[str, str]
) -> list[str]:
    subset = exp3[exp3["lookback"] == lookback].copy()
    means = subset.groupby("model_id")[["mse", "mae"]].mean()
    extrema: dict[tuple[str, str, str], tuple[float, float]] = {}
    for dataset, _ in DATASETS:
        for scenario, _ in SCENARIOS:
            rows = subset[
                (subset["base_dataset"] == dataset)
                & (subset["missing_scenario"] == scenario)
            ]
            for metric in ("mse", "mae"):
                extrema[(dataset, scenario, metric)] = _best_second(rows[metric])
    for metric in ("mse", "mae"):
        extrema[("mean", "mean", metric)] = _best_second(means[metric])

    def model_row(model_id: str) -> str:
        model_rows = subset[subset["model_id"] == model_id].set_index(
            ["base_dataset", "missing_scenario"]
        )
        cells: list[str] = []
        for dataset, _ in DATASETS:
            for scenario, _ in SCENARIOS:
                for metric in ("mse", "mae"):
                    value = float(model_rows.loc[(dataset, scenario), metric])
                    best, second = extrema[(dataset, scenario, metric)]
                    cells.append(_latex_value(value, best, second))
        for metric in ("mse", "mae"):
            value = float(means.loc[model_id, metric])
            best, second = extrema[("mean", "mean", metric)]
            cells.append(_latex_value(value, best, second))
        return names[model_id] + " & " + " & ".join(cells) + r" \\"

    dataset_header = " & ".join(
        rf"\multicolumn{{8}}{{c}}{{{label}}}" for _, label in DATASETS
    )
    scenario_header = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{scenario_label}}}"
        for _ in DATASETS
        for _, scenario_label in SCENARIOS
    )
    metric_header = " & ".join(["MSE & MAE"] * 17)
    colspec = "l" + "r" * 34
    return [
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{EXP-3 forecasting performance at missing ratio 0.3 and lookback {lookback}. "
        r"Bold and underlined entries denote the best and second-best result in each condition.}",
        rf"\label{{tab:exp3_full_{lookback}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        "Model & " + dataset_header + r" & \multicolumn{2}{c}{Mean} \\",
        r"\cmidrule(lr){2-9}\cmidrule(lr){10-17}\cmidrule(lr){18-25}"
        r"\cmidrule(lr){26-33}\cmidrule(lr){34-35}",
        " & " + scenario_header + r" & \multicolumn{2}{c}{All conditions} \\",
        " & " + metric_header + r" \\",
        r"\midrule",
        r"\multicolumn{35}{l}{\textit{Missing-aware models (direct missing input)}} \\",
        *[model_row(model_id) for model_id in AWARE_MODELS],
        r"\midrule",
        r"\multicolumn{35}{l}{\textit{Non-missing-aware models (SAITS imputation)}} \\",
        *[model_row(model_id) for model_id in NON_MISSING_MODELS],
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        r"\clearpage",
    ]


def _write_exp3_table(exp3: pd.DataFrame, names: dict[str, str]) -> Path:
    sections: list[str] = []
    for lookback in LOOKBACKS:
        sections.extend(_exp3_table_for_lookback(exp3, lookback, names))
    path = OUTPUT_DIR / "exp3_full_results_table.tex"
    path.write_text(
        _tex_document(
            "EXP-3: Forecasting under Different Missing Scenarios",
            "Missing ratio is fixed at 0.3 and forecast horizon at 96. "
            "Missing-aware models consume incomplete inputs directly; "
            "non-missing-aware models use SAITS-imputed inputs.",
            sections,
        ),
        encoding="utf-8",
    )
    return path


def _comparison_table_for_lookback(
    exp3: pd.DataFrame,
    exp5: pd.DataFrame,
    lookback: int,
    names: dict[str, str],
) -> list[str]:
    exp3_block = exp3[
        (exp3["lookback"] == lookback)
        & (exp3["missing_scenario"] == "Subsequence/Block Missing")
    ].copy()
    exp5_block = exp5[exp5["lookback"] == lookback].copy()

    rows_data: list[tuple[str, str, pd.DataFrame]] = []
    for model_id in AWARE_MODELS:
        rows_data.append(
            (
                model_id,
                "Direct missing input",
                exp3_block[exp3_block["model_id"] == model_id],
            )
        )
    for model_id in NON_MISSING_MODELS:
        rows_data.append(
            (model_id, "SAITS", exp3_block[exp3_block["model_id"] == model_id])
        )
        rows_data.append(
            (model_id, "Zero", exp5_block[exp5_block["model_id"] == model_id])
        )

    extrema: dict[tuple[str, str], tuple[float, float]] = {}
    for dataset, _ in DATASETS:
        for metric in ("mse", "mae"):
            values = pd.Series(
                [
                    float(frame.loc[frame["base_dataset"] == dataset, metric].iloc[0])
                    for _, _, frame in rows_data
                ]
            )
            extrema[(dataset, metric)] = _best_second(values)
    mean_values: dict[tuple[str, str], float] = {}
    for model_id, strategy, frame in rows_data:
        for metric in ("mse", "mae"):
            mean_values[(model_id + strategy, metric)] = float(frame[metric].mean())
    for metric in ("mse", "mae"):
        extrema[("mean", metric)] = _best_second(
            pd.Series(
                [mean_values[(model_id + strategy, metric)] for model_id, strategy, _ in rows_data]
            )
        )

    def result_row(model_id: str, strategy: str, frame: pd.DataFrame) -> str:
        cells: list[str] = []
        for dataset, _ in DATASETS:
            dataset_row = frame[frame["base_dataset"] == dataset]
            for metric in ("mse", "mae"):
                value = float(dataset_row[metric].iloc[0])
                best, second = extrema[(dataset, metric)]
                cells.append(_latex_value(value, best, second))
        for metric in ("mse", "mae"):
            value = mean_values[(model_id + strategy, metric)]
            best, second = extrema[("mean", metric)]
            cells.append(_latex_value(value, best, second))
        return names[model_id] + " & " + strategy + " & " + " & ".join(cells) + r" \\"

    aware_rows = [result_row(*row) for row in rows_data[: len(AWARE_MODELS)]]
    non_rows = [result_row(*row) for row in rows_data[len(AWARE_MODELS) :]]
    headers = " & ".join(
        [rf"\multicolumn{{2}}{{c}}{{{label}}}" for _, label in DATASETS]
        + [r"\multicolumn{2}{c}{Mean}"]
    )
    cmidrules = "".join(
        rf"\cmidrule(lr){{{start}-{start + 1}}}" for start in range(3, 13, 2)
    )
    return [
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{Block-missing forecasting at ratio 0.3 and lookback {lookback}: "
        r"EXP-3 direct/SAITS protocols versus the EXP-5 zero-imputation protocol.}",
        rf"\label{{tab:exp3_exp5_block_{lookback}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{llrrrrrrrrrr}",
        r"\toprule",
        "Model & Input strategy & " + headers + r" \\",
        cmidrules,
        r" & & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE & MSE & MAE \\",
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Missing-aware models (EXP-3)}} \\",
        *aware_rows,
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Non-missing-aware models (EXP-3 SAITS / EXP-5 Zero)}} \\",
        *non_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]


def _write_comparison_table(
    exp3: pd.DataFrame, exp5: pd.DataFrame, names: dict[str, str]
) -> Path:
    sections: list[str] = []
    for lookback in LOOKBACKS:
        sections.extend(
            _comparison_table_for_lookback(exp3, exp5, lookback, names)
        )
    path = OUTPUT_DIR / "exp3_exp5_block_ratio_0.3_comparison.tex"
    path.write_text(
        _tex_document(
            "EXP-3 and EXP-5: Block-Missing Comparison",
            "All results use subsequence/block missingness at ratio 0.3 and forecast "
            "horizon 96. EXP-3 uses direct missing input for missing-aware models and "
            "SAITS for non-missing-aware models; EXP-5 uses zero imputation.",
            sections,
        ),
        encoding="utf-8",
    )
    return path


def _plot_scenario_rank(
    exp3: pd.DataFrame, names: dict[str, str]
) -> tuple[Path, Path, Path]:
    ranked = exp3.copy()
    rank_keys = ["base_dataset", "lookback", "missing_scenario"]
    ranked["mse_rank"] = ranked.groupby(rank_keys)["mse"].rank(method="average")
    ranked["mae_rank"] = ranked.groupby(rank_keys)["mae"].rank(method="average")
    ranked["combined_rank"] = (ranked["mse_rank"] + ranked["mae_rank"]) / 2.0
    matrix = (
        ranked.groupby(["model_id", "missing_scenario"])["combined_rank"]
        .mean()
        .unstack("missing_scenario")
        .reindex(index=ALL_EXP3_MODELS, columns=[scenario for scenario, _ in SCENARIOS])
    )
    matrix.index = [names[model_id] for model_id in matrix.index]
    matrix.columns = [label for _, label in SCENARIOS]
    csv_path = OUTPUT_DIR / "exp3_scenario_mean_rank.csv"
    matrix.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    image = ax.imshow(
        matrix.to_numpy(),
        cmap="YlGnBu_r",
        aspect="auto",
        vmin=1,
        vmax=len(ALL_EXP3_MODELS),
    )
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xlabel("Missing scenario (ratio 0.3)")
    ax.set_ylabel("Forecasting model")
    ax.set_title("EXP-3 mean performance rank by missing scenario")
    ax.axhline(len(AWARE_MODELS) - 0.5, color="white", linewidth=2.0)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = float(matrix.iloc[row, col])
            ax.text(
                col,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 8 else "black",
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Mean rank (1 = best)")
    fig.text(
        0.5,
        0.025,
        "Ranks average MSE and MAE over four datasets and lookbacks 96/336; "
        "the horizontal divider separates missing-aware and non-missing-aware models.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.27, right=0.91, top=0.92, bottom=0.16)
    png = OUTPUT_DIR / "exp3_scenario_mean_rank.png"
    pdf = OUTPUT_DIR / "exp3_scenario_mean_rank.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf, csv_path


def _plot_block_imputation_ratio(
    exp3: pd.DataFrame,
    exp5: pd.DataFrame,
    names: dict[str, str],
) -> tuple[Path, Path, Path]:
    saits = exp3[
        (exp3["missing_scenario"] == "Subsequence/Block Missing")
        & exp3["model_id"].isin(NON_MISSING_MODELS)
    ].copy()
    zero = exp5.copy()
    keys = ["model_id", "base_dataset", "lookback"]
    paired = saits.merge(zero, on=keys, suffixes=("_saits", "_zero"), validate="one_to_one")
    for metric in ("mse", "mae"):
        paired[f"{metric}_ratio_zero_over_saits"] = (
            paired[f"{metric}_zero"] / paired[f"{metric}_saits"]
        )
    summary = (
        paired.groupby("model_id")[
            ["mse_ratio_zero_over_saits", "mae_ratio_zero_over_saits"]
        ]
        .agg(lambda values: float(np.exp(np.log(values).mean())))
        .reindex(NON_MISSING_MODELS)
    )
    summary.insert(0, "model", [names[model_id] for model_id in summary.index])
    csv_path = OUTPUT_DIR / "exp3_exp5_block_zero_vs_saits_ratio.csv"
    summary.to_csv(csv_path, index_label="model_id")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.8), sharey=True)
    y = np.arange(len(summary))
    for ax, metric in zip(axes, ("mse", "mae")):
        values = summary[f"{metric}_ratio_zero_over_saits"].to_numpy()
        ax.scatter(values, y, color="#3B75AF", s=50, zorder=3)
        for ypos, value in zip(y, values):
            ax.plot([1.0, value], [ypos, ypos], color="0.65", linewidth=1.2, zorder=1)
            ax.text(value * 1.03, ypos, f"{value:.2f}x", va="center", fontsize=8)
        ax.axvline(1.0, color="0.25", linestyle="--", linewidth=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xlim(0.85, float(values.max()) * 1.18)
        ax.set_xlabel(f"Zero / SAITS {metric.upper()} ratio")
        ax.set_title(f"{metric.upper()} error ratio")
        ax.grid(axis="x", color="0.88", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y, summary["model"])
    axes[0].set_ylabel("Non-missing-aware model")
    axes[0].invert_yaxis()
    fig.suptitle("Block missingness at ratio 0.3: Zero imputation versus SAITS")
    fig.text(
        0.5,
        0.025,
        "Geometric mean of paired ratios over four datasets and lookbacks 96/336; "
        "the dashed reference denotes equal error.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.86, bottom=0.18, wspace=0.08)
    png = OUTPUT_DIR / "exp3_exp5_block_zero_vs_saits.png"
    pdf = OUTPUT_DIR / "exp3_exp5_block_zero_vs_saits.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf, csv_path


def main() -> int:
    names = _display_names()
    exp3, exp5 = _load_data()

    exp3_export = OUTPUT_DIR / "exp3_publication_data.csv"
    exp3[
        [
            "model_id",
            "family",
            "input_strategy",
            "base_dataset",
            "missing_scenario",
            "missing_ratio",
            "lookback",
            "mse",
            "mae",
        ]
    ].to_csv(exp3_export, index=False)

    outputs = [
        exp3_export,
        _write_exp3_table(exp3, names),
        _write_comparison_table(exp3, exp5, names),
        *_plot_scenario_rank(exp3, names),
        *_plot_block_imputation_ratio(exp3, exp5, names),
    ]
    for path in outputs:
        print(f"wrote {path}")
    print(
        f"exp3_table_dimensions_per_lookback={len(ALL_EXP3_MODELS)}x35 "
        f"comparison_table_dimensions_per_lookback="
        f"{len(AWARE_MODELS) + 2 * len(NON_MISSING_MODELS)}x12"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
