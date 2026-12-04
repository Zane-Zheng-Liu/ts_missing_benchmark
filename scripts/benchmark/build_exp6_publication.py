"""Build publication tables for EXP-6 (naturally missing datasets).

Tables cross-reference EXP-3 and EXP-4 so natural-missing results can be read
as a check on the synthetic-missing findings.
"""

from __future__ import annotations

import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ts_missing_benchmark.data.data_source import LocalDataSource
from ts_missing_benchmark.evaluation.rolling_forecast import NATURAL_UNSCORED_FEATURES

RESULTS_ROOT = REPO_ROOT / "outputs" / "benchmark_results"


def _latest_exp6_results() -> Path:
    versions: list[tuple[int, Path]] = []
    for path in RESULTS_ROOT.glob("exp6_final_v*"):
        match = re.fullmatch(r"exp6_final_v(\d+)", path.name)
        if match and path.is_dir():
            versions.append((int(match.group(1)), path))
    if not versions:
        raise FileNotFoundError("No exp6_final_v* result directory found")
    return max(versions)[1]


EXP6_RESULTS = _latest_exp6_results()
EXP3_DATA = RESULTS_ROOT / "exp3" / "exp3_publication_data.csv"
EXP4_DATA = RESULTS_ROOT / "exp4" / "exp4_exp5_publication_data.csv"
OUTPUT_DIR = RESULTS_ROOT / "exp6"
GROUPS_PATH = REPO_ROOT / "config" / "model_groups.yaml"

DATASETS = [
    ("PhysioNet2012", "PhysioNet 2012"),
    ("Air_Quality", "Air Quality"),
    ("Human_Activity", "Human Activity"),
]
LOOKBACKS = [96, 336]
AWARE_MODELS = ["channel_tokenformer", "astg", "moses", "timeperceiver", "ode_rnn", "s4m"]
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
ALL_MODELS = AWARE_MODELS + NON_MISSING_MODELS
EXP3_SCENARIOS = [
    ("Point Missing", "Point"),
    ("Row Missing", "Row"),
    ("Subsequence/Block Missing", "Block"),
    ("Irregular Missing", "Irregular"),
]
EXP4_RATIOS = [0.1, 0.3, 0.5, 0.7]
# Descriptive mapping chosen from the missingness statistics in Table 2.
NEAREST_SYNTHETIC = {
    "PhysioNet2012": "High-ratio irregular, channel-heterogeneous",
    "Air_Quality": "Low-ratio point/irregular (EXP-3 point; EXP-4 ratio 0.1)",
    "Human_Activity": "Very-high-ratio irregular (beyond EXP-4 ratio 0.7)",
}


def _display_names() -> dict[str, str]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    return {
        model["id"]: model["display_name"]
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }


def _load_exp6() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    problems: list[str] = []
    expected = len(DATASETS) * len(LOOKBACKS)
    for model_id in ALL_MODELS:
        path = EXP6_RESULTS / f"{model_id}_results.csv"
        if not path.is_file():
            problems.append(f"{model_id}: missing {path}")
            continue
        frame = pd.read_csv(path)
        failed = int((frame["run_status"] != "success").sum())
        missing_metrics = int(frame[["mse", "mae"]].isna().sum().sum())
        if len(frame) != expected or failed or missing_metrics:
            problems.append(
                f"{model_id}: rows={len(frame)}, failed={failed}, missing_metrics={missing_metrics}"
            )
        frames.append(frame)
    if problems:
        raise RuntimeError("Incomplete EXP-6 data:\n  - " + "\n  - ".join(problems))
    df = pd.concat(frames, ignore_index=True)
    df["family"] = np.where(df["model_id"].isin(AWARE_MODELS), "Missing-aware", "Non-missing-aware")
    return df


def _best_second(values: pd.Series) -> tuple[float, float]:
    unique = sorted(values.astype(float).unique())
    return unique[0], unique[min(1, len(unique) - 1)]


def _latex_value(value: float, best: float | None = None, second: float | None = None, digits: int = 4) -> str:
    text = f"{value:.{digits}f}"
    if best is not None and np.isclose(value, best):
        return rf"\textbf{{{text}}}"
    if second is not None and np.isclose(value, second):
        return rf"\underline{{{text}}}"
    return text


def _latex_pct(value: float) -> str:
    return rf"{value:+.1f}\%"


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


SETTING = (
    "EXP-6 evaluates forecasting on three naturally incomplete datasets. The forecast horizon is 96, "
    "the split is 7:1:2, and the seed is 2026. Missing-aware models consume the incomplete series "
    "directly; non-missing-aware models use SAITS-imputed inputs. Test MSE and MAE are computed only "
    "on originally observed entries, so imputed values are never used as ground truth. PhysioNet2012 "
    "is scored on its 36 time-varying clinical channels; identifiers, the hour index, and per-record "
    "static variables remain model inputs but are excluded from scoring."
)


def _full_table_for_lookback(df: pd.DataFrame, names: dict[str, str], lookback: int) -> list[str]:
    subset = df[df["lookback"] == lookback]
    means = subset.groupby("model_id")[["mse", "mae"]].mean()
    extrema = {
        (dataset, metric): _best_second(subset.loc[subset["base_dataset"] == dataset, metric])
        for dataset, _ in DATASETS
        for metric in ("mse", "mae")
    }
    for metric in ("mse", "mae"):
        extrema[("mean", metric)] = _best_second(means[metric])

    def model_row(model_id: str) -> str:
        rows = subset[subset["model_id"] == model_id].set_index("base_dataset")
        cells: list[str] = []
        for dataset, _ in DATASETS:
            for metric in ("mse", "mae"):
                cells.append(_latex_value(float(rows.loc[dataset, metric]), *extrema[(dataset, metric)]))
        for metric in ("mse", "mae"):
            cells.append(_latex_value(float(means.loc[model_id, metric]), *extrema[("mean", metric)]))
        return names[model_id] + " & " + " & ".join(cells) + r" \\"

    n_cols = 1 + 2 * (len(DATASETS) + 1)
    dataset_header = " & ".join(rf"\multicolumn{{2}}{{c}}{{{label}}}" for _, label in DATASETS)
    cmidrules = "".join(
        rf"\cmidrule(lr){{{start}-{start + 1}}}" for start in range(2, n_cols, 2)
    )
    return [
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{EXP-6 forecasting performance on naturally missing datasets at lookback {lookback}. "
        r"Errors are computed on originally observed test entries only. Bold and underlined entries "
        r"denote the best and second-best result in each column.}",
        rf"\label{{tab:exp6_full_{lookback}}}",
        r"\small",
        r"\setlength{\tabcolsep}{3.2pt}",
        rf"\begin{{tabular}}{{l{'r' * (n_cols - 1)}}}",
        r"\toprule",
        "Model & " + dataset_header + r" & \multicolumn{2}{c}{Mean} \\",
        cmidrules,
        " & " + " & ".join(["MSE & MAE"] * (len(DATASETS) + 1)) + r" \\",
        r"\midrule",
        rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{Missing-aware models (direct missing input)}}}} \\",
        *[model_row(model_id) for model_id in AWARE_MODELS],
        r"\midrule",
        rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{Non-missing-aware models (SAITS imputation)}}}} \\",
        *[model_row(model_id) for model_id in NON_MISSING_MODELS],
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]


def _full_table_sections(df: pd.DataFrame, names: dict[str, str]) -> list[str]:
    sections: list[str] = []
    for lookback in LOOKBACKS:
        sections.extend(_full_table_for_lookback(df, names, lookback))
    return sections


def _missingness_stats() -> pd.DataFrame:
    source = LocalDataSource(repo_root=REPO_ROOT)
    rows: list[dict[str, object]] = []
    for dataset, label in DATASETS:
        loaded = source.load_resolved(source.resolve_natural(dataset))
        unscored = NATURAL_UNSCORED_FEATURES.get(dataset, frozenset())
        scored = [j for j, name in enumerate(loaded.feature_names) if name not in unscored]
        mask = ~np.isfinite(loaded.values[:, scored])
        gaps: list[np.ndarray] = []
        for column in mask.T:
            edges = np.diff(np.r_[0, column.astype(np.int8), 0])
            gaps.append(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1))
        gap = np.concatenate(gaps)
        per_channel = mask.mean(axis=0)
        rows.append(
            {
                "base_dataset": dataset,
                "dataset": label,
                "length": int(mask.shape[0]),
                "channels": int(mask.shape[1]),
                "missing_rate": float(mask.mean()),
                "rows_any_missing": float(mask.any(axis=1).mean()),
                "rows_fully_missing": float(mask.all(axis=1).mean()),
                "gap_median": float(np.median(gap)),
                "gap_p90": float(np.percentile(gap, 90)),
                "channel_missing_min": float(per_channel.min()),
                "channel_missing_max": float(per_channel.max()),
                "nearest_synthetic": NEAREST_SYNTHETIC[dataset],
            }
        )
    return pd.DataFrame(rows)


def _missingness_sections(stats: pd.DataFrame) -> list[str]:
    def pct(value: float) -> str:
        return rf"{100.0 * value:.1f}\%"

    body = [
        " & ".join(
            [
                row.dataset,
                f"{row.length:,}",
                str(row.channels),
                pct(row.missing_rate),
                pct(row.rows_any_missing),
                pct(row.rows_fully_missing),
                f"{row.gap_median:.0f} / {row.gap_p90:.0f}",
                f"{pct(row.channel_missing_min)}--{pct(row.channel_missing_max)}",
                row.nearest_synthetic,
            ]
        )
        + r" \\"
        for row in stats.itertuples()
    ]
    sections = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Missingness characteristics of the EXP-6 datasets, computed on the forecasting channels. "
        r"For PhysioNet2012, these are the 36 scored time-varying clinical channels. "
        r"Gap length is the run length of consecutive missing steps within a channel. The last column "
        r"names the closest synthetic setting from EXP-3/EXP-4 and is descriptive only.}",
        r"\label{tab:exp6_missingness}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrl}",
        r"\toprule",
        r"Dataset & Length & Channels & Missing rate & Rows with any missing & Fully missing rows "
        r"& Gap median / p90 & Per-channel missing & Closest synthetic setting \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]
    return sections


def _family_gap_rows(exp6: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    exp3 = pd.read_csv(EXP3_DATA)
    exp4 = pd.read_csv(EXP4_DATA)
    exp4 = exp4[exp4["family"] != "Non-missing-aware + Zero"].copy()
    exp4["family"] = exp4["family"].replace({"Non-missing-aware + SAITS": "Non-missing-aware"})

    records: list[dict[str, object]] = []

    def add(group: str, setting: str, missing_rate: str, frame: pd.DataFrame) -> None:
        means = frame.groupby("family")[["mse", "mae"]].mean()
        aware, saits = means.loc["Missing-aware"], means.loc["Non-missing-aware"]
        records.append(
            {
                "group": group,
                "setting": setting,
                "missing_rate": missing_rate,
                "aware_mse": aware["mse"],
                "aware_mae": aware["mae"],
                "saits_mse": saits["mse"],
                "saits_mae": saits["mae"],
                "gap_mse_pct": 100.0 * (aware["mse"] / saits["mse"] - 1.0),
                "gap_mae_pct": 100.0 * (aware["mae"] / saits["mae"] - 1.0),
            }
        )

    for scenario, label in EXP3_SCENARIOS:
        add("EXP-3 (synthetic, ratio 0.3)", label, "0.30", exp3[exp3["missing_scenario"] == scenario])
    for ratio in EXP4_RATIOS:
        add("EXP-4 (synthetic block)", f"Ratio {ratio:g}", f"{ratio:.2f}", exp4[exp4["missing_ratio"] == ratio])
    ordered = stats.sort_values("missing_rate")
    for row in ordered.itertuples():
        add("EXP-6 (natural)", row.dataset, f"{row.missing_rate:.2f}", exp6[exp6["base_dataset"] == row.base_dataset])
    add("EXP-6 (natural)", "All natural datasets", "--", exp6)
    return pd.DataFrame(records)


def _family_gap_sections(gaps: pd.DataFrame) -> list[str]:
    rows: list[str] = []
    for group, frame in gaps.groupby("group", sort=False):
        if rows:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{group}}}}} \\")
        for row in frame.itertuples():
            better = "SAITS" if row.gap_mse_pct > 0 else "Missing-aware"
            rows.append(
                " & ".join(
                    [
                        row.setting,
                        row.missing_rate,
                        _latex_value(row.aware_mse),
                        _latex_value(row.aware_mae),
                        _latex_value(row.saits_mse),
                        _latex_value(row.saits_mae),
                        _latex_pct(row.gap_mse_pct),
                        _latex_pct(row.gap_mae_pct),
                        better,
                    ]
                )
                + r" \\"
            )
    sections = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Family-level error under synthetic (EXP-3, EXP-4) and natural (EXP-6) missingness. "
        r"Each cell averages all member models (S4M included) over the datasets and lookbacks 96 and 336 "
        r"of the given setting. EXP-3 and EXP-4 rows are recomputed from their official publication data "
        r"with zero-imputation units excluded. Gap is the relative error of the missing-aware family "
        r"against the SAITS family; positive values mean SAITS imputation yields lower error. EXP-6 rows "
        r"are sorted by natural missing rate.}",
        r"\label{tab:exp6_family_gap}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrrrl}",
        r"\toprule",
        r"Setting & Missing rate & \multicolumn{2}{c}{Missing-aware} & \multicolumn{2}{c}{Non-missing-aware + SAITS} "
        r"& \multicolumn{2}{c}{Gap (aware vs.\ SAITS)} & Lower error \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r" &  & MSE & MAE & MSE & MAE & MSE & MAE &  \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]
    return sections


def _mean_ranks(frame: pd.DataFrame, condition: list[str]) -> pd.Series:
    ranked = frame.copy()
    ranked["rank"] = ranked.groupby(condition)["mse"].rank(method="average")
    return ranked.groupby("model_id")["rank"].mean()


def _rank_table_data(exp6: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    exp3 = pd.read_csv(EXP3_DATA)
    exp4 = pd.read_csv(EXP4_DATA)
    exp4 = exp4[exp4["family"] != "Non-missing-aware + Zero"]
    columns = {
        "EXP-3": _mean_ranks(exp3, ["base_dataset", "missing_scenario", "lookback"]),
        "EXP-4": _mean_ranks(exp4, ["base_dataset", "missing_ratio", "lookback"]),
    }
    for dataset, label in DATASETS:
        columns[label] = _mean_ranks(exp6[exp6["base_dataset"] == dataset], ["lookback"])
    columns["EXP-6 overall"] = _mean_ranks(exp6, ["base_dataset", "lookback"])
    table = pd.DataFrame(columns).loc[ALL_MODELS]

    def corr(reference: str) -> dict[str, tuple[float, float]]:
        out = {}
        for column in table.columns[2:]:
            result = spearmanr(table[column], table[reference])
            out[column] = (float(result.statistic), float(result.pvalue))
        return out

    return table, corr("EXP-3"), corr("EXP-4")


def _rank_sections(table: pd.DataFrame, rho3: dict, rho4: dict, names: dict[str, str]) -> list[str]:
    columns = list(table.columns)
    extrema = {column: _best_second(table[column]) for column in columns}

    def model_row(model_id: str) -> str:
        cells = [
            _latex_value(float(table.loc[model_id, column]), *extrema[column], digits=2)
            for column in columns
        ]
        return names[model_id] + " & " + " & ".join(cells) + r" \\"

    def stars(p: float) -> str:
        return "**" if p < 0.01 else ("*" if p < 0.05 else "")

    def rho_row(label: str, rho: dict) -> str:
        cells = ["--", "--"] + [
            f"{rho[column][0]:+.2f}{stars(rho[column][1])}" for column in columns[2:]
        ]
        return label + " & " + " & ".join(cells) + r" \\"

    n_cols = len(columns) + 1
    exp6_span = len(columns) - 2
    sections = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Model ranking consistency between synthetic and natural missingness. Entries are mean "
        r"MSE ranks among the 14 models (1 is best), computed within each dataset--condition--lookback cell "
        r"and then averaged; EXP-4 excludes zero-imputation units. The bottom rows report Spearman rank "
        r"correlation between each EXP-6 column and the EXP-3 or EXP-4 ranking "
        r"(* \(p<0.05\), ** \(p<0.01\)). Bold and underlined entries denote the best and second-best rank.}",
        r"\label{tab:exp6_rank_consistency}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{l{'r' * len(columns)}}}",
        r"\toprule",
        r"Model & \multicolumn{2}{c}{Synthetic} & "
        + rf"\multicolumn{{{exp6_span}}}{{c}}{{EXP-6 (natural)}} \\",
        rf"\cmidrule(lr){{2-3}}\cmidrule(lr){{4-{n_cols}}}",
        " & " + " & ".join(columns[:2] + [c.replace("EXP-6 overall", "Overall") for c in columns[2:]]) + r" \\",
        r"\midrule",
        rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{Missing-aware models (direct missing input)}}}} \\",
        *[model_row(model_id) for model_id in AWARE_MODELS],
        r"\midrule",
        rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{Non-missing-aware models (SAITS imputation)}}}} \\",
        *[model_row(model_id) for model_id in NON_MISSING_MODELS],
        r"\midrule",
        rho_row(r"Spearman \(\rho\) vs.\ EXP-3", rho3),
        rho_row(r"Spearman \(\rho\) vs.\ EXP-4", rho4),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]
    return sections


def main() -> int:
    names = _display_names()
    exp6 = _load_exp6()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    export = OUTPUT_DIR / "exp6_publication_data.csv"
    exp6[["model_id", "family", "base_dataset", "lookback", "imputation_method", "mse", "mae"]].sort_values(
        ["family", "model_id", "base_dataset", "lookback"]
    ).to_csv(export, index=False)

    stats = _missingness_stats()
    stats.to_csv(OUTPUT_DIR / "exp6_missingness_stats.csv", index=False)
    gaps = _family_gap_rows(exp6, stats)
    gaps.to_csv(OUTPUT_DIR / "exp6_family_gap_data.csv", index=False)
    ranks, rho3, rho4 = _rank_table_data(exp6)
    ranks.rename(index=names).to_csv(OUTPUT_DIR / "exp6_rank_consistency_data.csv")

    sections = [
        *_missingness_sections(stats),
        *_full_table_sections(exp6, names),
        *_family_gap_sections(gaps),
        *_rank_sections(ranks, rho3, rho4, names),
    ]
    tables = OUTPUT_DIR / "exp6_tables.tex"
    tables.write_text(
        _tex_document("EXP-6: Forecasting on Naturally Missing Datasets", SETTING, sections),
        encoding="utf-8",
    )
    for path in (export, tables):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
