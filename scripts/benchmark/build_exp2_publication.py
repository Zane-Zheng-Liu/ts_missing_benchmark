"""Build publication-ready EXP-2 tables and model-family comparison figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp2"
GROUPS_PATH = REPO_ROOT / "config" / "model_groups.yaml"
DATASETS = [
    ("ETTm1", "ETTm1"),
    ("electricity", "Electricity"),
    ("weather", "Weather"),
    ("exchange_rate", "Exchange Rate"),
]
LOOKBACKS = [96, 336]
FAMILY_LABELS = {
    "missing-aware": "Missing-aware",
    "non-missing-aware": "Non-missing-aware",
}
COLORS = {
    "missing-aware": "#E45756",
    "non-missing-aware": "#4C78A8",
}


def _load_model_metadata() -> tuple[list[str], list[str], dict[str, str]]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    # Formal EXP-2 publication set: all active missing-aware models plus the
    # selected non-missing subset (includes ConDyGNet / CGTFra / TimeES).
    benchmark = yaml.safe_load(
        (REPO_ROOT / "config" / "benchmark_missing_forecasting.yaml").read_text(
            encoding="utf-8"
        )
    )
    selected_non = {
        str(model_id)
        for model_id in benchmark.get("model_subsets", {}).get(
            "selected_non_missing_models", []
        )
    }
    aware = [
        model["id"]
        for model in groups["missing_aware_forecasting_models"]["models"]
        if model.get("status") == "active"
    ]
    non = [
        model["id"]
        for model in groups["non_missing_forecasting_models"]["models"]
        if model.get("status") == "active" and model["id"] in selected_non
    ]
    display_names = {
        model["id"]: model["display_name"]
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }
    return aware, non, display_names


def _load_results() -> tuple[pd.DataFrame, list[str], list[str], dict[str, str]]:
    aware, non, display_names = _load_model_metadata()
    expected = set(aware + non)
    files = sorted(RESULTS_DIR.glob("*_results.csv"))
    frames = [pd.read_csv(path) for path in files]
    if not frames:
        raise FileNotFoundError(f"No *_results.csv files found under {RESULTS_DIR}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["model_id"].isin(expected)].copy()
    df["mse"] = pd.to_numeric(df["mse"], errors="coerce")
    df["mae"] = pd.to_numeric(df["mae"], errors="coerce")

    problems: list[str] = []
    for model_id in aware + non:
        rows = df[df["model_id"] == model_id]
        failed = int((rows["run_status"] != "success").sum())
        if len(rows) != 8 or failed or rows[["mse", "mae"]].isna().any().any():
            problems.append(
                f"{model_id}: rows={len(rows)}, failed={failed}, "
                f"missing_metrics={int(rows[['mse', 'mae']].isna().sum().sum())}"
            )
    if problems:
        raise RuntimeError("EXP-2 results are incomplete:\n  - " + "\n  - ".join(problems))

    df["family"] = df["model_id"].map(
        lambda model_id: "missing-aware" if model_id in aware else "non-missing-aware"
    )
    df["model"] = df["model_id"].map(display_names)
    return df, aware, non, display_names


def _latex_value(
    value: float,
    *,
    best: float,
    second: float,
) -> str:
    text = f"{value:.4f}"
    if value == best:
        return rf"\textbf{{{text}}}"
    if value == second:
        return rf"\underline{{{text}}}"
    return text


def _best_and_second(values: pd.Series) -> tuple[float, float]:
    unique = sorted(values.astype(float).unique())
    if len(unique) < 2:
        return unique[0], unique[0]
    return unique[0], unique[1]


def _table_for_lookback(
    df: pd.DataFrame,
    lookback: int,
    aware: list[str],
    non: list[str],
    display_names: dict[str, str],
) -> list[str]:
    subset = df[df["lookback"] == lookback].copy()
    means = subset.groupby("model_id")[["mse", "mae"]].mean()

    extrema: dict[tuple[str, str], tuple[float, float]] = {}
    for dataset, _ in DATASETS:
        dataset_rows = subset[subset["base_dataset"] == dataset]
        for metric in ("mse", "mae"):
            extrema[(dataset, metric)] = _best_and_second(dataset_rows[metric])
    for metric in ("mse", "mae"):
        extrema[("mean", metric)] = _best_and_second(means[metric])

    def model_row(model_id: str) -> str:
        model_rows = subset[subset["model_id"] == model_id].set_index("base_dataset")
        cells: list[str] = []
        for dataset, _ in DATASETS:
            for metric in ("mse", "mae"):
                value = float(model_rows.loc[dataset, metric])
                best, second = extrema[(dataset, metric)]
                cells.append(_latex_value(value, best=best, second=second))
        for metric in ("mse", "mae"):
            value = float(means.loc[model_id, metric])
            best, second = extrema[("mean", metric)]
            cells.append(_latex_value(value, best=best, second=second))
        return display_names[model_id] + " & " + " & ".join(cells) + r" \\"

    aware_rows = [model_row(model_id) for model_id in aware]
    non_rows = [model_row(model_id) for model_id in non]
    headers = " & ".join(
        [rf"\multicolumn{{2}}{{c}}{{{label}}}" for _, label in DATASETS]
        + [r"\multicolumn{2}{c}{Mean}"]
    )
    cmidrules = "".join(
        rf"\cmidrule(lr){{{start}-{start + 1}}}" for start in range(2, 12, 2)
    )
    metric_headers = " & ".join(["MSE & MAE"] * 5)
    return [
        r"\begin{landscape}",
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{Clean-data forecasting performance with lookback length {lookback}. "
        r"Best and second-best results are shown in bold and underlined, respectively.}",
        rf"\label{{tab:exp2_lookback_{lookback}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        "Model & " + headers + r" \\",
        cmidrules,
        " & " + metric_headers + r" \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Missing-aware models}} \\",
        *aware_rows,
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Non-missing-aware models}} \\",
        *non_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\end{landscape}",
        r"\clearpage",
    ]


def _write_latex_report(
    df: pd.DataFrame,
    aware: list[str],
    non: list[str],
    display_names: dict[str, str],
) -> Path:
    sections: list[str] = []
    for lookback in LOOKBACKS:
        sections.extend(_table_for_lookback(df, lookback, aware, non, display_names))

    path = RESULTS_DIR / "exp2_results_table.tex"
    path.write_text(
        "\n".join(
            [
                r"\documentclass[11pt]{article}",
                r"\usepackage[T1]{fontenc}",
                r"\usepackage[a4paper,margin=15mm]{geometry}",
                r"\usepackage{booktabs}",
                r"\usepackage{pdflscape}",
                r"\title{EXP-2: Clean-Data Forecasting Comparison}",
                r"\author{}",
                r"\date{}",
                r"\begin{document}",
                r"\maketitle",
                r"\section*{Experimental setting}",
                r"All models are evaluated on fully observed data with forecast horizon 96. "
                r"Results are reported separately for lookback lengths 96 and 336. "
                r"The horizontal rule in each table separates missing-aware and "
                r"non-missing-aware forecasting models.",
                *sections,
                r"\end{document}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _plot_family_comparison(
    df: pd.DataFrame,
    aware: list[str],
    non: list[str],
    display_names: dict[str, str],
) -> tuple[Path, Path, Path]:
    model_by_lookback = (
        df.groupby(["model_id", "family", "lookback"])["mse"]
        .mean()
        .unstack("lookback")
    )
    family_by_lookback = df.groupby(["family", "lookback"])["mse"].mean().unstack()

    family_orders: dict[str, list[str]] = {}
    for family, model_ids in [
        ("missing-aware", aware),
        ("non-missing-aware", non),
    ]:
        family_table = model_by_lookback.loc[
            [(model_id, family) for model_id in model_ids]
        ].copy()
        family_table["sort_value"] = family_table[LOOKBACKS].mean(axis=1)
        family_orders[family] = (
            family_table.sort_values("sort_value")
            .index.get_level_values("model_id")
            .tolist()
        )

    rows: list[dict[str, object]] = []
    for family in ("missing-aware", "non-missing-aware"):
        rows.append(
            {
                "label": f"{FAMILY_LABELS[family]} mean",
                "family": family,
                "is_mean": True,
                96: float(family_by_lookback.loc[family, 96]),
                336: float(family_by_lookback.loc[family, 336]),
            }
        )
        for model_id in family_orders[family]:
            rows.append(
                {
                    "label": display_names[model_id],
                    "family": family,
                    "is_mean": False,
                    96: float(model_by_lookback.loc[(model_id, family), 96]),
                    336: float(model_by_lookback.loc[(model_id, family), 336]),
                }
            )

    graphpad_rows: list[dict[str, object]] = []
    for index, row in enumerate(rows):
        if index == len(aware) + 1:
            graphpad_rows.append(
                {"Row title": "", "Lookback 96": "", "Lookback 336": ""}
            )
        graphpad_rows.append(
            {
                "Row title": row["label"],
                "Lookback 96": row[96],
                "Lookback 336": row[336],
            }
        )
    graphpad_csv = RESULTS_DIR / "exp2_graphpad_mean_mse.csv"
    pd.DataFrame(graphpad_rows).to_csv(graphpad_csv, index=False)

    positions = list(range(len(aware) + 1)) + list(
        range(len(aware) + 2, len(aware) + len(non) + 3)
    )
    labels = [str(row["label"]) for row in rows]
    values_96 = [float(row[96]) for row in rows]
    values_336 = [float(row[336]) for row in rows]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(9.4, 8.4), constrained_layout=True)

    for position, left, right, row in zip(
        positions, values_96, values_336, rows
    ):
        ax.plot(
            [left, right],
            [position, position],
            color="0.68" if not row["is_mean"] else "0.35",
            linewidth=1.0 if not row["is_mean"] else 1.8,
            zorder=1,
        )

    ax.scatter(
        values_96,
        positions,
        color="#D9922E",
        marker="o",
        s=45,
        label="Lookback 96",
        zorder=3,
    )
    ax.scatter(
        values_336,
        positions,
        color="#3977A8",
        marker="s",
        s=40,
        label="Lookback 336",
        zorder=3,
    )

    mean_indices = [0, len(aware) + 1]
    mean_positions = [positions[index] for index in mean_indices]
    ax.axhspan(
        positions[0] - 0.45,
        positions[len(aware)] + 0.45,
        color=COLORS["missing-aware"],
        alpha=0.045,
        zorder=0,
    )
    ax.axhspan(
        positions[len(aware) + 1] - 0.45,
        positions[-1] + 0.45,
        color=COLORS["non-missing-aware"],
        alpha=0.045,
        zorder=0,
    )
    ax.axhline(len(aware) + 0.5, color="0.25", linewidth=0.9)
    for index, position in zip(mean_indices, mean_positions):
        ax.text(
            values_96[index] + 0.008,
            position - 0.18,
            f"{values_96[index]:.4f}",
            color="#9A5F15",
            va="center",
            fontsize=9,
        )
        ax.text(
            values_336[index] + 0.008,
            position + 0.18,
            f"{values_336[index]:.4f}",
            color="#285B82",
            va="center",
            fontsize=9,
        )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    for tick, row in zip(ax.get_yticklabels(), rows):
        if row["is_mean"]:
            tick.set_fontweight("bold")
    ax.set_xlim(0.15, max(values_96 + values_336) + 0.045)
    ax.set_xlabel("Mean MSE across ETTm1, Electricity, Weather, and Exchange Rate")
    ax.set_ylabel("Forecasting model")
    ax.set_title("EXP-2 clean-data forecasting performance")
    ax.grid(axis="x", color="0.86", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=False, ncol=2)

    png = RESULTS_DIR / "exp2_model_family_comparison.png"
    pdf = RESULTS_DIR / "exp2_model_family_comparison.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return png, pdf, graphpad_csv


def main() -> int:
    df, aware, non, display_names = _load_results()
    detail_csv = RESULTS_DIR / "exp2_publication_data.csv"
    df[
        [
            "model",
            "model_id",
            "family",
            "base_dataset",
            "lookback",
            "mse",
            "mae",
        ]
    ].to_csv(detail_csv, index=False)
    table = _write_latex_report(df, aware, non, display_names)
    png, pdf, graphpad_csv = _plot_family_comparison(df, aware, non, display_names)

    family = df.groupby("family")[["mse", "mae"]].mean()
    print(f"wrote {table}")
    print(f"wrote {detail_csv}")
    print(f"wrote {png}")
    print(f"wrote {pdf}")
    print(f"wrote {graphpad_csv}")
    print(family.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
