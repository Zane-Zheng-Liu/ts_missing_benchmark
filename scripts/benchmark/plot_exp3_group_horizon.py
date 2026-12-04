"""Plot EXP-3 horizon-wise errors for two forecasting-model groups."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HISTORY = (
    REPO_ROOT
    / "outputs"
    / "benchmark_results"
    / "exp3"
    / "eval_horizon_history.csv"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark_results" / "exp3"

AWARE_MODELS = (
    "channel_tokenformer",
    "astg",
    "moses",
    "timeperceiver",
    "ode_rnn",
    "s4m",
)
NON_MISSING_MODELS = (
    "dlinear",
    "patchtst",
    "itransformer",
    "timesnet",
    "timemixer",
    "softs",
    "vpnet",
    "sempo",
)
MODEL_NAMES = {
    "channel_tokenformer": "Channel TokenFormer",
    "astg": "ASTGI",
    "moses": "MOSES",
    "timeperceiver": "TimePerceiver",
    "ode_rnn": "ODE-RNN",
    "s4m": "S4M",
    "dlinear": "DLinear",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "timesnet": "TimesNet",
    "timemixer": "TimeMixer",
    "softs": "SOFTS",
    "vpnet": "VPNet",
    "sempo": "SEMPO",
}
MODEL_COLORS = {
    "channel_tokenformer": "#9E0142",
    "astg": "#D53E4F",
    "moses": "#F46D43",
    "timeperceiver": "#7B3294",
    "ode_rnn": "#C51B7D",
    "s4m": "#E08214",
    "dlinear": "#053061",
    "patchtst": "#2166AC",
    "itransformer": "#4393C3",
    "timesnet": "#1B9E77",
    "timemixer": "#4DAF4A",
    "softs": "#00A6A6",
    "vpnet": "#7570B3",
    "sempo": "#4D4D4D",
}
SCENARIOS = [
    ("Point Missing", "Point missing"),
    ("Row Missing", "Row missing"),
    ("Subsequence/Block Missing", "Block missing"),
    ("Irregular Missing", "Irregular missing"),
]
LOOKBACKS = [96, 336]
DATASET_NAMES = {
    "ETTm1": "ETTm1",
    "electricity": "Electricity",
    "weather": "Weather",
    "exchange_rate": "Exchange Rate",
}


def _load_history(path: Path, dataset: str) -> pd.DataFrame:
    history = pd.read_csv(path)
    required = {
        "model_id",
        "base_dataset",
        "missing_scenario",
        "missing_ratio",
        "lookback",
        "horizon_step",
        "mse",
        "mae",
    }
    missing = required.difference(history.columns)
    if missing:
        raise ValueError(f"History file is missing columns: {sorted(missing)}")

    selected_models = set(AWARE_MODELS) | set(NON_MISSING_MODELS)
    data = history[
        (history["base_dataset"] == dataset)
        & np.isclose(pd.to_numeric(history["missing_ratio"]), 0.3)
        & history["model_id"].isin(selected_models)
        & history["lookback"].isin(LOOKBACKS)
        & history["missing_scenario"].isin([scenario for scenario, _ in SCENARIOS])
    ].copy()
    data["mse"] = pd.to_numeric(data["mse"], errors="coerce")
    data["mae"] = pd.to_numeric(data["mae"], errors="coerce")
    data["horizon_step"] = pd.to_numeric(data["horizon_step"], errors="coerce")
    data["group"] = np.where(
        data["model_id"].isin(AWARE_MODELS),
        "Missing-aware",
        "Non-missing-aware + SAITS",
    )

    duplicate_keys = [
        "model_id",
        "missing_scenario",
        "lookback",
        "horizon_step",
    ]
    if data.duplicated(duplicate_keys).any():
        raise ValueError(f"Duplicate model/horizon observations found for {dataset}")
    if data[["mse", "mae", "horizon_step"]].isna().any().any():
        raise ValueError(f"Non-numeric horizon metrics found for {dataset}")
    run_sizes = data.groupby(["model_id", "missing_scenario", "lookback"]).size()
    if not run_sizes.eq(96).all():
        raise ValueError(f"Incomplete horizon trajectories found for {dataset}")
    return data


def plot_dataset(
    history_path: Path,
    output_dir: Path,
    dataset: str,
    metric: str,
) -> tuple[Path, Path, Path]:
    data = _load_history(history_path, dataset)
    dataset_name = DATASET_NAMES.get(dataset, dataset)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titleweight": "semibold",
            "axes.labelcolor": "#30343B",
            "xtick.color": "#4B5058",
            "ytick.color": "#4B5058",
        }
    )
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(15.2, 7.8),
        sharex=True,
        sharey=True,
        facecolor="#FAFAF8",
    )
    for ax in axes.flat:
        ax.set_facecolor("#FFFFFF")

    for row, lookback in enumerate(LOOKBACKS):
        for col, (scenario, scenario_label) in enumerate(SCENARIOS):
            ax = axes[row, col]
            panel = data[
                (data["lookback"] == lookback)
                & (data["missing_scenario"] == scenario)
            ]
            for model_id in AWARE_MODELS + NON_MISSING_MODELS:
                trajectory = panel[panel["model_id"] == model_id].sort_values(
                    "horizon_step"
                )
                ax.plot(
                    trajectory["horizon_step"],
                    trajectory[metric],
                    color=MODEL_COLORS[model_id],
                    linestyle="-" if model_id in AWARE_MODELS else (0, (4, 2)),
                    linewidth=1.35,
                    alpha=0.9,
                    zorder=2,
                )

            if row == 0:
                ax.set_title(scenario_label, fontsize=11.5, pad=10)
            if col == 0:
                ax.set_ylabel(
                    f"Lookback {lookback}\n{metric.upper()}", fontsize=10.5
                )
            if row == 1:
                ax.set_xlabel("Forecast horizon step")
            ax.set_xlim(1, 96)
            ax.set_xticks([1, 24, 48, 72, 96])
            ax.grid(axis="y", color="#D9DDE2", linewidth=0.7, alpha=0.8)
            ax.grid(axis="x", color="#E8EAED", linewidth=0.5, alpha=0.55)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#BCC1C7")
            ax.spines["bottom"].set_color("#BCC1C7")

    aware_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model_id],
            linewidth=1.8,
            linestyle="-",
            label=MODEL_NAMES[model_id],
        )
        for model_id in AWARE_MODELS
    ]
    non_missing_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model_id],
            linewidth=1.8,
            linestyle=(0, (4, 2)),
            label=MODEL_NAMES[model_id],
        )
        for model_id in NON_MISSING_MODELS
    ]
    fig.legend(
        handles=aware_handles,
        title="Missing-aware",
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.27, 0.015),
        handlelength=2.5,
        columnspacing=1.5,
        fontsize=8.6,
        title_fontsize=9.5,
    )
    fig.legend(
        handles=non_missing_handles,
        title="Non-missing-aware + SAITS",
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.73, 0.015),
        handlelength=2.5,
        columnspacing=1.35,
        fontsize=8.6,
        title_fontsize=9.5,
    )
    fig.suptitle(
        f"{dataset_name}: {metric.upper()} across the prediction horizon",
        x=0.075,
        y=0.965,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color="#20242A",
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.9,
        bottom=0.205,
        wspace=0.12,
        hspace=0.26,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"exp3_{dataset.lower()}_model_horizon_{metric}"
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    csv_path = output_dir / f"{stem}_data.csv"
    data[
        [
            "model_id",
            "group",
            "base_dataset",
            "missing_scenario",
            "missing_ratio",
            "lookback",
            "horizon_step",
            metric,
        ]
    ].to_csv(csv_path, index=False)
    fig.savefig(png_path, dpi=320, facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png_path, pdf_path, csv_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset", default="ETTm1")
    parser.add_argument("--metric", choices=["mse", "mae"], default="mse")
    parser.add_argument("--all-datasets", action="store_true")
    args = parser.parse_args()
    datasets = list(DATASET_NAMES) if args.all_datasets else [args.dataset]
    for dataset in datasets:
        for metric in (["mse", "mae"] if args.all_datasets else [args.metric]):
            for path in plot_dataset(
                args.history, args.output_dir, dataset, metric
            ):
                print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
