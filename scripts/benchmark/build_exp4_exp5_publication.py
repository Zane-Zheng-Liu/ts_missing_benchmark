"""Build publication tables for EXP-4 missing-ratio results and the EXP-5 zero control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "outputs" / "benchmark_results"
EXP4_DIR = RESULTS_ROOT / "exp4"
EXP5_DIR = RESULTS_ROOT / "exp5"
OUTPUT_DIR = EXP4_DIR
GROUPS_PATH = REPO_ROOT / "config" / "model_groups.yaml"

DATASETS = [
    ("ETTm1", "ETTm1"),
    ("electricity", "Electricity"),
    ("weather", "Weather"),
    ("exchange_rate", "Exchange Rate"),
]
LOOKBACKS = [96, 336]
RATIOS = [0.1, 0.3, 0.5, 0.7]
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


def _display_names() -> dict[str, str]:
    groups = yaml.safe_load(GROUPS_PATH.read_text(encoding="utf-8"))
    return {
        model["id"]: model["display_name"]
        for group in groups.values()
        if isinstance(group, dict)
        for model in group.get("models", [])
    }


def _available_models(directory: Path, model_ids: list[str]) -> list[str]:
    return [
        model_id
        for model_id in model_ids
        if (directory / f"{model_id}_results.csv").is_file()
    ]


def _load_model_results(
    directory: Path, model_ids: list[str], expected_rows: int
) -> pd.DataFrame:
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
        if len(frame) != expected_rows or failed or missing_metrics:
            problems.append(
                f"{model_id}: rows={len(frame)}, failed={failed}, "
                f"missing_metrics={missing_metrics}"
            )
        frames.append(frame)
    if problems:
        raise RuntimeError("Incomplete result data:\n  - " + "\n  - ".join(problems))
    return pd.concat(frames, ignore_index=True)


def _load_units(names: dict[str, str]) -> pd.DataFrame:
    # Allow partial formal sets while later EXP-5 results catch up.
    aware_ids = _available_models(EXP4_DIR, AWARE_MODELS)
    non_missing_ids = _available_models(EXP4_DIR, NON_MISSING_MODELS)
    exp5_ids = _available_models(EXP5_DIR, NON_MISSING_MODELS)
    if not aware_ids and not non_missing_ids:
        raise RuntimeError(f"No EXP-4 result CSVs found under {EXP4_DIR}")
    if not exp5_ids:
        raise RuntimeError(f"No EXP-5 result CSVs found under {EXP5_DIR}")

    exp4 = _load_model_results(EXP4_DIR, aware_ids + non_missing_ids, 32)
    exp5 = _load_model_results(EXP5_DIR, exp5_ids, 32)

    exp4 = exp4[
        (exp4["missing_scenario"] == "Subsequence/Block Missing")
        & exp4["base_dataset"].isin([dataset for dataset, _ in DATASETS])
        & exp4["lookback"].isin(LOOKBACKS)
        & exp4["missing_ratio"].astype(float).isin(RATIOS)
    ].copy()
    exp5 = exp5[
        (exp5["missing_scenario"] == "Subsequence/Block Missing")
        & exp5["base_dataset"].isin([dataset for dataset, _ in DATASETS])
        & exp5["lookback"].isin(LOOKBACKS)
        & exp5["missing_ratio"].astype(float).isin(RATIOS)
    ].copy()

    expected_exp4 = (
        len(aware_ids + non_missing_ids) * len(DATASETS) * len(LOOKBACKS) * len(RATIOS)
    )
    expected_exp5 = len(exp5_ids) * len(DATASETS) * len(LOOKBACKS) * len(RATIOS)
    if len(exp4) != expected_exp4:
        raise RuntimeError(f"Expected {expected_exp4} EXP-4 rows, got {len(exp4)}")
    if len(exp5) != expected_exp5:
        raise RuntimeError(f"Expected {expected_exp5} EXP-5 rows, got {len(exp5)}")

    aware = exp4[exp4["model_id"].isin(aware_ids)].copy()
    saits = exp4[exp4["model_id"].isin(non_missing_ids)].copy()
    zero = exp5.copy()

    aware["family"] = "Missing-aware"
    aware["input_protocol"] = "Direct missing input"
    aware["unit_id"] = aware["model_id"] + "|direct"
    aware["unit_name"] = aware["model_id"].map(names)

    saits["family"] = "Non-missing-aware + SAITS"
    saits["input_protocol"] = "SAITS imputation"
    saits["unit_id"] = saits["model_id"] + "|SAITS"
    saits["unit_name"] = saits["model_id"].map(names) + " + SAITS"

    zero["family"] = "Non-missing-aware + Zero"
    zero["input_protocol"] = "Zero imputation"
    zero["unit_id"] = zero["model_id"] + "|Zero"
    zero["unit_name"] = zero["model_id"].map(names) + " + Zero"

    combined = pd.concat([aware, saits, zero], ignore_index=True)
    combined["missing_ratio"] = combined["missing_ratio"].astype(float)
    return combined


def _unit_order(df: pd.DataFrame | None = None) -> list[tuple[str, str, str]]:
    present = (
        set(df["unit_id"].astype(str))
        if df is not None and "unit_id" in df.columns
        else None
    )
    order: list[tuple[str, str, str]] = []
    for model_id in AWARE_MODELS:
        unit_id = model_id + "|direct"
        if present is None or unit_id in present:
            order.append((unit_id, model_id, "Direct missing input"))
    for model_id in NON_MISSING_MODELS:
        unit_id = model_id + "|SAITS"
        if present is None or unit_id in present:
            order.append((unit_id, model_id, "SAITS imputation"))
    for model_id in NON_MISSING_MODELS:
        unit_id = model_id + "|Zero"
        if present is None or unit_id in present:
            order.append((unit_id, model_id, "Zero imputation"))
    return order


def _units_by_family(
    units: list[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    aware = [unit for unit in units if unit[0].endswith("|direct")]
    saits = [unit for unit in units if unit[0].endswith("|SAITS")]
    zero = [unit for unit in units if unit[0].endswith("|Zero")]
    return aware, saits, zero


def _best_second(values: pd.Series) -> tuple[float, float]:
    unique = sorted(values.astype(float).unique())
    return unique[0], unique[min(1, len(unique) - 1)]


def _latex_value(value: float, best: float | None = None, second: float | None = None) -> str:
    text = f"{value:.4f}" if value < 100 else f"{value:.2f}"
    if best is not None and np.isclose(value, best):
        return rf"\textbf{{{text}}}"
    if second is not None and np.isclose(value, second):
        return rf"\underline{{{text}}}"
    return text


def _latex_pct(value: float) -> str:
    signed = f"{value:+.1f}" if abs(value) < 100 else f"{value:+.0f}"
    return rf"{signed}\%"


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


def _full_table_for_lookback(df: pd.DataFrame, lookback: int) -> list[str]:
    subset = df[df["lookback"] == lookback].copy()
    units = _unit_order(subset)
    aware_units, saits_units, zero_units = _units_by_family(units)
    means = subset.groupby("unit_id")[["mse", "mae"]].mean()
    extrema: dict[tuple[str, float, str], tuple[float, float]] = {}
    for dataset, _ in DATASETS:
        for ratio in RATIOS:
            rows = subset[
                (subset["base_dataset"] == dataset)
                & (subset["missing_ratio"] == ratio)
            ]
            for metric in ("mse", "mae"):
                extrema[(dataset, ratio, metric)] = _best_second(rows[metric])
    for metric in ("mse", "mae"):
        extrema[("mean", 0.0, metric)] = _best_second(means[metric])

    def model_row(unit_id: str, unit_name: str) -> str:
        model_rows = subset[subset["unit_id"] == unit_id].set_index(
            ["base_dataset", "missing_ratio"]
        )
        cells: list[str] = []
        for dataset, _ in DATASETS:
            for ratio in RATIOS:
                for metric in ("mse", "mae"):
                    value = float(model_rows.loc[(dataset, ratio), metric])
                    best, second = extrema[(dataset, ratio, metric)]
                    cells.append(_latex_value(value, best, second))
        for metric in ("mse", "mae"):
            value = float(means.loc[unit_id, metric])
            best, second = extrema[("mean", 0.0, metric)]
            cells.append(_latex_value(value, best, second))
        return unit_name + " & " + " & ".join(cells) + r" \\"

    names = {unit_id: subset.loc[subset["unit_id"] == unit_id, "unit_name"].iloc[0] for unit_id, _, _ in units}
    dataset_header = " & ".join(
        rf"\multicolumn{{8}}{{c}}{{{label}}}" for _, label in DATASETS
    )
    ratio_header = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{ratio:g}}}"
        for _ in DATASETS
        for ratio in RATIOS
    )
    metric_header = " & ".join(["MSE & MAE"] * 17)
    colspec = "l" + "r" * 34
    return [
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{Forecasting performance under subsequence/block missingness at lookback {lookback}. "
        r"Missing-aware models consume incomplete inputs directly. Non-missing-aware models are "
        r"reported as model--imputer units, using SAITS (EXP-4) or zero imputation (EXP-5 control). "
        r"Bold and underlined entries denote the best and second-best result in each condition.}",
        rf"\label{{tab:exp4_full_{lookback}}}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        "Model & " + dataset_header + r" & \multicolumn{2}{c}{Mean} \\",
        r"\cmidrule(lr){2-9}\cmidrule(lr){10-17}\cmidrule(lr){18-25}"
        r"\cmidrule(lr){26-33}\cmidrule(lr){34-35}",
        " & " + ratio_header + r" & \multicolumn{2}{c}{All conditions} \\",
        " & " + metric_header + r" \\",
        r"\midrule",
        r"\multicolumn{35}{l}{\textit{Missing-aware models (direct missing input)}} \\",
        *[model_row(unit_id, names[unit_id]) for unit_id, _, _ in aware_units],
        r"\midrule",
        r"\multicolumn{35}{l}{\textit{Non-missing-aware models with SAITS imputation (EXP-4)}} \\",
        *[model_row(unit_id, names[unit_id]) for unit_id, _, _ in saits_units],
        r"\midrule",
        r"\multicolumn{35}{l}{\textit{Non-missing-aware models with zero imputation (EXP-5 control)}} \\",
        *[model_row(unit_id, names[unit_id]) for unit_id, _, _ in zero_units],
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        r"\clearpage",
    ]


def _write_full_table(df: pd.DataFrame) -> Path:
    sections: list[str] = []
    for lookback in LOOKBACKS:
        sections.extend(_full_table_for_lookback(df, lookback))
    path = OUTPUT_DIR / "exp4_full_results_table.tex"
    path.write_text(
        _tex_document(
            "EXP-4 and EXP-5: Forecasting under Increasing Block Missingness",
            "The missing scenario is subsequence/block missingness. The forecast horizon is 96. "
            "Each non-missing-aware backbone is treated as a distinct model--imputer unit "
            "(backbone + SAITS, or backbone + zero fill). Missing-aware models receive "
            "incomplete inputs directly. Ratio 0.3 reuses the EXP-3 block-missing protocol.",
            sections,
        ),
        encoding="utf-8",
    )
    return path


def _sensitivity_table_for_condition(
    df: pd.DataFrame,
    *,
    dataset: str,
    dataset_label: str,
    lookback: int,
) -> list[str]:
    subset = df[
        (df["base_dataset"] == dataset) & (df["lookback"] == lookback)
    ].copy()
    units = _unit_order(subset)
    aware_units, saits_units, zero_units = _units_by_family(units)
    if subset.duplicated(["unit_id", "missing_ratio"]).any():
        raise RuntimeError(
            f"Duplicate EXP-4/EXP-5 rows for {dataset_label}, lookback {lookback}"
        )
    summary = subset.set_index(["unit_id", "missing_ratio"])[["mse", "mae"]].sort_index()
    expected_index = pd.MultiIndex.from_product(
        [[unit_id for unit_id, _, _ in units], RATIOS],
        names=["unit_id", "missing_ratio"],
    )
    missing = expected_index.difference(summary.index)
    if len(missing):
        raise RuntimeError(
            f"Missing EXP-4/EXP-5 cells for {dataset_label}, lookback {lookback}: "
            f"{list(missing)}"
        )

    extrema: dict[tuple[float, str], tuple[float, float]] = {}
    for ratio in RATIOS:
        for metric in ("mse", "mae"):
            extrema[(ratio, metric)] = _best_second(
                summary.xs(ratio, level="missing_ratio")[metric]
            )

    def model_row(unit_id: str, unit_name: str) -> str:
        cells: list[str] = []
        base = summary.loc[(unit_id, 0.1)]
        for ratio in RATIOS:
            mse = float(summary.loc[(unit_id, ratio), "mse"])
            mae = float(summary.loc[(unit_id, ratio), "mae"])
            best_mse, second_mse = extrema[(ratio, "mse")]
            best_mae, second_mae = extrema[(ratio, "mae")]
            cells.append(_latex_value(mse, best_mse, second_mse))
            cells.append(_latex_value(mae, best_mae, second_mae))
            if ratio == 0.1:
                continue
            cells.append(_latex_pct(100.0 * (mse / float(base["mse"]) - 1.0)))
            cells.append(_latex_pct(100.0 * (mae / float(base["mae"]) - 1.0)))
        return unit_name + " & " + " & ".join(cells) + r" \\"

    names = {
        unit_id: subset.loc[subset["unit_id"] == unit_id, "unit_name"].iloc[0]
        for unit_id, _, _ in units
    }
    slug = dataset.lower().replace(" ", "_")
    header = (
        r"Model & \multicolumn{2}{c}{Ratio 0.1} "
        r"& \multicolumn{4}{c}{Ratio 0.3} "
        r"& \multicolumn{4}{c}{Ratio 0.5} "
        r"& \multicolumn{4}{c}{Ratio 0.7} \\"
    )
    subheader = (
        r" & MSE & MAE & MSE & MAE & Rel.\(\Delta\)MSE & Rel.\(\Delta\)MAE "
        r"& MSE & MAE & Rel.\(\Delta\)MSE & Rel.\(\Delta\)MAE "
        r"& MSE & MAE & Rel.\(\Delta\)MSE & Rel.\(\Delta\)MAE \\"
    )
    return [
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{Sensitivity to the block-missing ratio on {dataset_label} "
        rf"with lookback {lookback}. Reported MSE and MAE are the official "
        r"EXP-4 / EXP-5 scores for this dataset--lookback pair, not cross-dataset "
        r"averages. Relative increases are computed against each unit's own "
        r"ratio-0.1 score under the same condition. Bold and underlined entries "
        r"denote the best and second-best absolute error in each column.}",
        rf"\label{{tab:exp4_sensitivity_{slug}_{lookback}}}",
        r"\small",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrrrr}",
        r"\toprule",
        header,
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}",
        subheader,
        r"\midrule",
        r"\multicolumn{15}{l}{\textit{Missing-aware models (direct missing input)}} \\",
        *[model_row(unit_id, names[unit_id]) for unit_id, _, _ in aware_units],
        r"\midrule",
        r"\multicolumn{15}{l}{\textit{Non-missing-aware models with SAITS imputation (EXP-4)}} \\",
        *[model_row(unit_id, names[unit_id]) for unit_id, _, _ in saits_units],
        r"\midrule",
        r"\multicolumn{15}{l}{\textit{Non-missing-aware models with zero imputation (EXP-5 control)}} \\",
        *[model_row(unit_id, names[unit_id]) for unit_id, _, _ in zero_units],
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        r"\clearpage",
    ]


def _write_sensitivity_table(df: pd.DataFrame) -> Path:
    sections: list[str] = []
    for dataset, dataset_label in DATASETS:
        for lookback in LOOKBACKS:
            sections.extend(
                _sensitivity_table_for_condition(
                    df,
                    dataset=dataset,
                    dataset_label=dataset_label,
                    lookback=lookback,
                )
            )
    path = OUTPUT_DIR / "exp4_ratio_sensitivity_table.tex"
    path.write_text(
        _tex_document(
            "EXP-4 and EXP-5: Missing-Ratio Sensitivity",
            "One table is reported for each dataset and lookback pair. "
            "MSE and MAE are the official per-condition scores. "
            "Relative increases use each model--imputer unit's ratio-0.1 score "
            "on the same dataset and lookback as the baseline.",
            sections,
        ),
        encoding="utf-8",
    )
    return path


def _write_zero_vs_saits_table(df: pd.DataFrame) -> Path:
    saits = df[df["family"] == "Non-missing-aware + SAITS"].copy()
    zero = df[df["family"] == "Non-missing-aware + Zero"].copy()
    keys = ["model_id", "base_dataset", "lookback", "missing_ratio"]
    paired = saits.merge(
        zero,
        on=keys,
        suffixes=("_saits", "_zero"),
        validate="one_to_one",
    )
    paired["mse_ratio"] = paired["mse_zero"] / paired["mse_saits"]
    paired["mae_ratio"] = paired["mae_zero"] / paired["mae_saits"]

    def geo_mean(values: pd.Series) -> float:
        return float(np.exp(np.log(values.astype(float)).mean()))

    paired_models = [
        model_id
        for model_id in NON_MISSING_MODELS
        if model_id in set(paired["model_id"].astype(str))
    ]
    names = {
        model_id: saits.loc[saits["model_id"] == model_id, "unit_name"].iloc[0].replace(
            " + SAITS", ""
        )
        for model_id in paired_models
    }

    def ratio_cells(frame: pd.DataFrame) -> list[str]:
        cells: list[str] = []
        for ratio in RATIOS:
            subset = frame[frame["missing_ratio"] == ratio]
            cells.append(f"{geo_mean(subset['mse_ratio']):.2f}")
            cells.append(f"{geo_mean(subset['mae_ratio']):.2f}")
        return cells

    rows: list[str] = []
    for model_id in paired_models:
        cells = ratio_cells(paired[paired["model_id"] == model_id])
        rows.append(names[model_id] + " & " + " & ".join(cells) + r" \\")
    overall = "Geometric mean & " + " & ".join(ratio_cells(paired)) + r" \\"

    lookback_rows: list[str] = []
    for lookback in LOOKBACKS:
        cells = ratio_cells(paired[paired["lookback"] == lookback])
        lookback_rows.append(rf"Lookback {lookback} & " + " & ".join(cells) + r" \\")

    dataset_rows: list[str] = []
    for dataset, label in DATASETS:
        cells = ratio_cells(paired[paired["base_dataset"] == dataset])
        dataset_rows.append(label + " & " + " & ".join(cells) + r" \\")

    header = " & ".join(rf"\multicolumn{{2}}{{c}}{{Ratio {ratio:g}}}" for ratio in RATIOS)
    metric_header = " & ".join(["MSE & MAE"] * 4)
    cmidrules = "".join(
        rf"\cmidrule(lr){{{start}-{start + 1}}}" for start in range(2, 10, 2)
    )
    sections = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Paired error inflation of zero imputation relative to SAITS for the same "
        r"non-missing-aware backbone, dataset, lookback, and missing ratio. Entries are "
        r"geometric-mean Zero/SAITS error ratios; a value of 1 denotes equal error.}",
        r"\label{tab:exp4_exp5_zero_vs_saits}",
        r"\small",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        "Backbone & " + header + r" \\",
        cmidrules,
        " & " + metric_header + r" \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{By forecasting backbone}} \\",
        *rows,
        r"\midrule",
        overall,
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{By lookback}} \\",
        *lookback_rows,
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{By dataset}} \\",
        *dataset_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        r"\clearpage",
    ]
    path = OUTPUT_DIR / "exp4_exp5_zero_vs_saits_table.tex"
    path.write_text(
        _tex_document(
            "EXP-5 Control: Zero Imputation versus SAITS",
            "Each ratio compares a non-missing-aware model trained on zero-filled inputs "
            "with the same backbone trained on SAITS-imputed inputs. Scoring uses the "
            "original complete series as ground truth in both protocols.",
            sections,
        ),
        encoding="utf-8",
    )
    return path


def _write_family_table(df: pd.DataFrame) -> Path:
    families = [
        ("Missing-aware", "Missing-aware (direct input)"),
        ("Non-missing-aware + SAITS", "Non-missing-aware + SAITS"),
        ("Non-missing-aware + Zero", "Non-missing-aware + Zero"),
    ]
    summary = (
        df.groupby(["family", "lookback", "missing_ratio"])[["mse", "mae"]]
        .mean()
        .sort_index()
    )
    pooled = df.groupby(["family", "missing_ratio"])[["mse", "mae"]].mean()

    def family_row(family: str, label: str, lookback: int | None) -> str:
        source = (
            summary.loc[(family, lookback)]
            if lookback is not None
            else pooled.loc[family]
        )
        cells: list[str] = []
        base_mse = float(source.loc[0.1, "mse"])
        base_mae = float(source.loc[0.1, "mae"])
        for ratio in RATIOS:
            mse = float(source.loc[ratio, "mse"])
            mae = float(source.loc[ratio, "mae"])
            cells.append(_latex_value(mse))
            cells.append(_latex_value(mae))
            if ratio == 0.1:
                continue
            cells.append(_latex_pct(100.0 * (mse / base_mse - 1.0)))
            cells.append(_latex_pct(100.0 * (mae / base_mae - 1.0)))
        lookback_text = "Pooled" if lookback is None else str(lookback)
        return label + " & " + lookback_text + " & " + " & ".join(cells) + r" \\"

    header = (
        r"Family & Lookback "
        r"& \multicolumn{2}{c}{Ratio 0.1} "
        r"& \multicolumn{4}{c}{Ratio 0.3} "
        r"& \multicolumn{4}{c}{Ratio 0.5} "
        r"& \multicolumn{4}{c}{Ratio 0.7} \\"
    )
    subheader = (
        r" &  & MSE & MAE & MSE & MAE & Rel.\(\Delta\)MSE & Rel.\(\Delta\)MAE "
        r"& MSE & MAE & Rel.\(\Delta\)MSE & Rel.\(\Delta\)MAE "
        r"& MSE & MAE & Rel.\(\Delta\)MSE & Rel.\(\Delta\)MAE \\"
    )
    rows: list[str] = []
    for family, label in families:
        for lookback in LOOKBACKS:
            rows.append(family_row(family, label, lookback))
        rows.append(family_row(family, label, None))
        if family != families[-1][0]:
            rows.append(r"\midrule")

    sections = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Family-level forecasting error under subsequence/block missingness. "
        r"Each cell averages the member models over four datasets. Pooled rows further "
        r"average lookbacks 96 and 336. Relative increases are computed against the "
        r"same family's ratio-0.1 mean.}",
        r"\label{tab:exp4_family_summary}",
        r"\small",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrrrrrrr}",
        r"\toprule",
        header,
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-16}",
        subheader,
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    path = OUTPUT_DIR / "exp4_family_summary_table.tex"
    path.write_text(
        _tex_document(
            "EXP-4 and EXP-5: Family-Level Missing-Ratio Summary",
            "Families correspond to missing-aware models with direct incomplete inputs, "
            "non-missing-aware models with SAITS imputation, and the same non-missing-aware "
            "backbones with zero imputation.",
            sections,
        ),
        encoding="utf-8",
    )
    return path


def main() -> int:
    names = _display_names()
    df = _load_units(names)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    export = OUTPUT_DIR / "exp4_exp5_publication_data.csv"
    df[
        [
            "unit_id",
            "unit_name",
            "model_id",
            "family",
            "input_protocol",
            "base_dataset",
            "missing_ratio",
            "lookback",
            "mse",
            "mae",
        ]
    ].sort_values(
        ["family", "model_id", "base_dataset", "lookback", "missing_ratio"]
    ).to_csv(export, index=False)

    outputs = [
        export,
        _write_full_table(df),
        _write_sensitivity_table(df),
        _write_zero_vs_saits_table(df),
        _write_family_table(df),
    ]
    for path in outputs:
        print(f"wrote {path}")
    print(f"main_table_units={df['unit_id'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
