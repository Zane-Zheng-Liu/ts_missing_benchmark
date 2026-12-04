"""Build EXP-1 tables and EXP-2 summary figures in their result directories.

Requires every expected model to have non-null MSE on all success rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "outputs" / "benchmark_results"
GROUPS_PATH = REPO_ROOT / "config" / "model_groups.yaml"
AWARE = {
    "astg",
    "channel_tokenformer",
    "moses",
    "ode_rnn",
    "timeperceiver",
    "s4m",
}


def _load_groups() -> tuple[list[str], list[str]]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    aware = [m["id"] for m in groups["missing_aware_forecasting_models"]["models"] if m.get("status") == "active"]
    non = [m["id"] for m in groups["non_missing_forecasting_models"]["models"] if m.get("status") == "active"]
    return aware, non


def _load_exp(exp_dir: Path) -> pd.DataFrame:
    files = sorted(exp_dir.glob("*_results.csv"))
    if not files:
        raise FileNotFoundError(f"No *_results.csv under {exp_dir}")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df["mse"] = pd.to_numeric(df["mse"], errors="coerce")
    df["mae"] = pd.to_numeric(df["mae"], errors="coerce")
    return df


def _require_complete(df: pd.DataFrame, *, expected_models: list[str], expected_rows: int, label: str) -> None:
    present = sorted(df["model_id"].astype(str).unique())
    missing_models = sorted(set(expected_models) - set(present))
    if missing_models:
        raise RuntimeError(f"{label}: missing result files/models: {missing_models}")
    extra = sorted(set(present) - set(expected_models))
    if extra:
        raise RuntimeError(f"{label}: unexpected models present: {extra}")

    problems: list[str] = []
    for model_id in expected_models:
        sub = df[df["model_id"] == model_id]
        if len(sub) != expected_rows:
            problems.append(f"{model_id}: rows={len(sub)} expected={expected_rows}")
            continue
        failed = int((sub["run_status"] != "success").sum())
        mse_na = int(sub["mse"].isna().sum())
        mae_na = int(sub["mae"].isna().sum())
        if failed or mse_na or mae_na:
            problems.append(
                f"{model_id}: failed={failed} mse_na={mse_na} mae_na={mae_na}"
            )
    if problems:
        raise RuntimeError(f"{label}: incomplete metrics:\n  - " + "\n  - ".join(problems))


def _latex_number(value: float, *, best: bool, second: bool, digits: int) -> str:
    text = f"{value:.{digits}f}"
    if best:
        return rf"\textbf{{{text}}}"
    if second:
        return rf"\underline{{{text}}}"
    return text


def _model_display_names() -> dict[str, str]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    return {
        model["id"]: model["display_name"]
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }


def _write_exp1_latex_table(
    table: pd.DataFrame,
    detail: pd.DataFrame,
    model_ids: list[str],
    path: Path,
) -> None:
    metric_columns = [
        "ettm1_mse",
        "ettm1_mae",
        "weather_mse",
        "weather_mae",
        "avg_rank_mse",
        "avg_rank_mae",
    ]
    best = {column: table[column].min() for column in metric_columns}
    second = {
        column: table.loc[table[column] > best[column], column].min()
        for column in metric_columns
    }
    best_wins = table["mse_rank1_count"].max()
    second_wins = table.loc[table["mse_rank1_count"] < best_wins, "mse_rank1_count"].max()

    rows: list[str] = []
    for row in table.itertuples(index=False):
        values = []
        for column, digits in [
            ("ettm1_mse", 4),
            ("ettm1_mae", 4),
            ("weather_mse", 4),
            ("weather_mae", 4),
            ("avg_rank_mse", 2),
            ("avg_rank_mae", 2),
        ]:
            value = float(getattr(row, column))
            values.append(
                _latex_number(
                    value,
                    best=value == best[column],
                    second=value == second[column],
                    digits=digits,
                )
            )
        wins = int(row.mse_rank1_count)
        values.append(
            _latex_number(
                float(wins),
                best=wins == best_wins,
                second=wins == second_wins,
                digits=0,
            )
        )
        rows.append(f"{row.imputation_method} & " + " & ".join(values) + r" \\")

    methods = ["Linear", "KNN", "SAITS", "CSDI", "rGAIN", "BRITS", "GP-VAE"]
    display_names = _model_display_names()
    detail_tables: list[str] = []
    for dataset, dataset_label in [("ETTm1", "ETTm1"), ("weather", "Weather")]:
        dataset_df = detail[detail["base_dataset"] == dataset]
        detail_rows: list[str] = []
        for model_id in model_ids:
            model_df = dataset_df[dataset_df["model_id"] == model_id].set_index(
                "imputation_method"
            )
            best_values = {
                metric: model_df.loc[methods, metric].min()
                for metric in ("mse", "mae")
            }
            second_values = {
                metric: model_df.loc[
                    model_df[metric] > best_values[metric], metric
                ].min()
                for metric in ("mse", "mae")
            }
            cells: list[str] = []
            for method in methods:
                for metric in ("mse", "mae"):
                    value = float(model_df.loc[method, metric])
                    cells.append(
                        _latex_number(
                            value,
                            best=value == best_values[metric],
                            second=value == second_values[metric],
                            digits=4,
                        )
                    )
            detail_rows.append(
                display_names.get(model_id, model_id)
                + " & "
                + " & ".join(cells)
                + r" \\"
            )

        method_headers = " & ".join(
            rf"\multicolumn{{2}}{{c}}{{{method}}}" for method in methods
        )
        cmidrules = "".join(
            rf"\cmidrule(lr){{{start}-{start + 1}}}"
            for start in range(2, 16, 2)
        )
        metric_headers = " & ".join(["MSE & MAE"] * len(methods))
        detail_tables.extend(
            [
                r"\begin{landscape}",
                r"\begin{table}[p]",
                r"\centering",
                rf"\caption{{Per-model forecasting performance on {dataset_label}.}}",
                rf"\label{{tab:exp1_{dataset.lower()}_detail}}",
                r"\scriptsize",
                r"\setlength{\tabcolsep}{2.7pt}",
                r"\begin{tabular}{l" + "cc" * len(methods) + "}",
                r"\toprule",
                "Model & " + method_headers + r" \\",
                cmidrules,
                " & " + metric_headers + r" \\",
                r"\midrule",
                *detail_rows,
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                r"\end{landscape}",
                r"\clearpage",
            ]
        )

    latex = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[a4paper,margin=18mm]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{pdflscape}",
            r"\title{EXP-1: Imputation Method Comparison}",
            r"\author{}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\section*{Experimental setting}",
            r"Forecast horizon and lookback are both 96. The missingness pattern is "
            r"subsequence missingness at a ratio of 0.3. Results cover 12 forecasting "
            r"models, two datasets, and seven imputation methods. Lower MSE, MAE, and "
            r"average rank indicate stronger performance.",
            r"\section*{Aggregate comparison}",
            r"\begin{table}[htbp]",
            r"\centering",
            r"\caption{Forecasting performance averaged over 12 models. Best and "
            r"second-best results are shown in bold and underlined, respectively.}",
            r"\label{tab:exp1_imputation}",
            r"\setlength{\tabcolsep}{5.5pt}",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"Imputation & \multicolumn{2}{c}{ETTm1} "
            r"& \multicolumn{2}{c}{Weather} & \multicolumn{2}{c}{Average rank} "
            r"& MSE wins \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r"& MSE & MAE & MSE & MAE & MSE & MAE & \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            r"\clearpage",
            r"\section*{Per-model results}",
            *detail_tables,
            r"\end{document}",
            "",
        ]
    )
    path.write_text(latex, encoding="utf-8")


def plot_exp1(out_dir: Path) -> dict:
    _, non = _load_groups()
    df = _load_exp(out_dir)
    _require_complete(df, expected_models=non, expected_rows=14, label="EXP-1")
    df = df[df["run_status"] == "success"].copy()

    keys = ["model_id", "base_dataset", "lookback"]
    df["rank_mse"] = df.groupby(keys)["mse"].rank(method="average", ascending=True)
    df["rank_mae"] = df.groupby(keys)["mae"].rank(method="average", ascending=True)
    imp = (
        df.groupby("imputation_method", as_index=False)
        .agg(
            mean_mse=("mse", "mean"),
            mean_mae=("mae", "mean"),
            avg_rank_mse=("rank_mse", "mean"),
            avg_rank_mae=("rank_mae", "mean"),
            n=("mse", "size"),
        )
        .sort_values("avg_rank_mse")
    )
    wins = (
        df.loc[df["rank_mse"] == 1]
        .groupby("imputation_method")
        .size()
        .reindex(imp["imputation_method"], fill_value=0)
    )
    imp["mse_rank1_count"] = wins.values
    summary_path = out_dir / "imputation_ranking_summary.csv"
    imp.to_csv(summary_path, index=False)

    per_dataset = (
        df.groupby(["imputation_method", "base_dataset"])[["mse", "mae"]]
        .mean()
        .unstack()
    )
    publication_table = imp[
        ["imputation_method", "avg_rank_mse", "avg_rank_mae", "mse_rank1_count"]
    ].copy()
    for dataset, prefix in [("ETTm1", "ettm1"), ("weather", "weather")]:
        publication_table[f"{prefix}_mse"] = publication_table["imputation_method"].map(
            per_dataset[("mse", dataset)]
        )
        publication_table[f"{prefix}_mae"] = publication_table["imputation_method"].map(
            per_dataset[("mae", dataset)]
        )
    publication_table = publication_table[
        [
            "imputation_method",
            "ettm1_mse",
            "ettm1_mae",
            "weather_mse",
            "weather_mae",
            "avg_rank_mse",
            "avg_rank_mae",
            "mse_rank1_count",
        ]
    ]
    table_csv = out_dir / "exp1_imputation_table.csv"
    table_tex = out_dir / "exp1_imputation_table.tex"
    detail_csv = out_dir / "exp1_imputation_detail.csv"
    publication_table.to_csv(table_csv, index=False)
    detail = df[
        [
            "base_dataset",
            "model_id",
            "imputation_method",
            "mse",
            "mae",
        ]
    ].sort_values(["base_dataset", "model_id", "imputation_method"])
    detail.to_csv(detail_csv, index=False)
    _write_exp1_latex_table(
        publication_table,
        detail,
        non,
        table_tex,
    )

    best = imp.iloc[0]
    return {
        "best_imputation": str(best["imputation_method"]),
        "avg_rank_mse": float(best["avg_rank_mse"]),
        "mean_mse": float(best["mean_mse"]),
        "summary_csv": str(summary_path),
        "table_csv": str(table_csv),
        "table_tex": str(table_tex),
        "detail_csv": str(detail_csv),
        "table": imp,
    }


def plot_exp2(out_dir: Path) -> dict:
    aware, non = _load_groups()
    expected = sorted(aware + non)
    df = _load_exp(out_dir)
    _require_complete(df, expected_models=expected, expected_rows=8, label="EXP-2")
    df = df[df["run_status"] == "success"].copy()
    df["family"] = df["model_id"].map(lambda m: "missing-aware" if m in AWARE else "non-missing-aware")

    keys = ["base_dataset", "lookback"]
    df["rank_mse"] = df.groupby(keys)["mse"].rank(method="average", ascending=True)
    model = (
        df.groupby(["model_id", "family"], as_index=False)
        .agg(mean_mse=("mse", "mean"), mean_mae=("mae", "mean"), avg_rank=("rank_mse", "mean"))
        .sort_values("avg_rank")
    )
    family = (
        df.groupby("family", as_index=False)
        .agg(mean_mse=("mse", "mean"), mean_mae=("mae", "mean"), avg_rank=("rank_mse", "mean"), n=("mse", "size"))
        .sort_values("avg_rank")
    )
    model_path = out_dir / "model_ranking_summary.csv"
    family_path = out_dir / "family_ranking_summary.csv"
    model.to_csv(model_path, index=False)
    family.to_csv(family_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), constrained_layout=True)
    colors = [
        "#E45756" if f == "missing-aware" else "#4C78A8" for f in model["family"]
    ]
    y = range(len(model))
    axes[0].barh(y, model["mean_mse"], color=colors)
    axes[0].set_yticks(list(y), model["model_id"].tolist())
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean MSE")
    axes[0].set_title("EXP-2: mean MSE by model")
    for i, v in enumerate(model["mean_mse"]):
        axes[0].text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)

    fam_colors = ["#E45756" if f == "missing-aware" else "#4C78A8" for f in family["family"]]
    axes[1].bar(family["family"], family["mean_mse"], color=fam_colors)
    axes[1].set_ylabel("Mean MSE")
    axes[1].set_title("EXP-2: family mean MSE")
    for x, v, r in zip(family["family"], family["mean_mse"], family["avg_rank"]):
        axes[1].text(x, v + 0.005, f"MSE={v:.3f}\nrank={r:.2f}", ha="center", fontsize=9)

    from matplotlib.patches import Patch

    axes[0].legend(
        handles=[
            Patch(color="#4C78A8", label="non-missing-aware"),
            Patch(color="#E45756", label="missing-aware"),
        ],
        loc="lower right",
        fontsize=8,
    )
    fig.suptitle("EXP-2 clean-data comparison (all 18 models)", fontsize=12)
    png = out_dir / "exp2_model_family_summary.png"
    pdf = out_dir / "exp2_model_family_summary.pdf"
    fig.savefig(png, dpi=160)
    fig.savefig(pdf)
    plt.close(fig)

    return {
        "best_model": str(model.iloc[0]["model_id"]),
        "best_family": str(family.iloc[0]["family"]),
        "model_csv": str(model_path),
        "family_csv": str(family_path),
        "png": str(png),
        "pdf": str(pdf),
        "model_table": model,
        "family_table": family,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=["exp1", "exp2", "both"], default="both")
    args = parser.parse_args()

    if args.exp in {"exp1", "both"}:
        info = plot_exp1(RESULTS_ROOT / "exp1")
        print("EXP-1 OK")
        print(f"  Best-IMP={info['best_imputation']} avg_rank_mse={info['avg_rank_mse']:.3f}")
        print(f"  wrote {info['table_tex']}")
        print(info["table"].to_string(index=False))

    if args.exp in {"exp2", "both"}:
        info = plot_exp2(RESULTS_ROOT / "exp2")
        print("EXP-2 OK")
        print(f"  best_model={info['best_model']} best_family={info['best_family']}")
        print(f"  wrote {info['png']}")
        print(info["family_table"].to_string(index=False))
        print(info["model_table"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
