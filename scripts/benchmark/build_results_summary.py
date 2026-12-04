"""Collect the current valid EXP-1..EXP-6 result files into outputs/benchmark_results/结果汇总.

The folder is rebuilt from scratch on every run so it only ever holds the latest
results. EXP-6 raw results come from the highest exp6_final_v* directory.
"""

from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "outputs" / "benchmark_results"
SUMMARY = RESULTS / "结果汇总"

MODEL_RESULTS = "各模型每次运行的 MSE/MAE 明细（一行一个 数据集×场景×lookback 组合），含 checkpoint 路径与运行状态"
PIPELINE_SUMMARY = "各模型的运行数、成功/失败数与平均 MSE/MAE 汇总"

EXPERIMENTS: dict[str, dict[str, object]] = {
    "exp1": {
        "title": "EXP-1 插补方法比较：不同插补方法 + 非缺失感知预测模型（ETTm1、Weather）",
        "files": [
            ("exp1/exp1_imputation_table.tex", "论文表：各插补方法在各数据集上的 MSE/MAE 与平均排名"),
            ("exp1/exp1_imputation_table.csv", "上表对应数据"),
            ("exp1/exp1_imputation_detail.csv", "插补方法 × 预测模型 × 数据集的完整明细"),
            ("exp1/imputation_ranking_summary.csv", "各插补方法的平均排名与第一名次数"),
            ("imputation_accuracy_block_missing.tex", "论文表：块状缺失下各插补方法自身的插补精度"),
            ("imputation_accuracy_block_missing.csv", "上表对应数据"),
            ("exp1/pipeline_summary.csv", PIPELINE_SUMMARY),
            ("exp1/*_results.csv", MODEL_RESULTS),
        ],
    },
    "exp2": {
        "title": "EXP-2 无缺失基线：所有模型在完整数据上的预测表现",
        "files": [
            ("exp2/exp2_results_table.tex", "论文表：无缺失数据上各模型的 MSE/MAE"),
            ("exp2/exp2_publication_data.csv", "上表对应数据"),
            ("exp2/exp2_model_family_comparison.pdf", "图：缺失感知 vs 非缺失感知两类模型对比（矢量图）"),
            ("exp2/exp2_model_family_comparison.png", "同上（位图，便于放 PPT）"),
            ("exp2/exp2_graphpad_mean_mse.csv", "GraphPad 作图用的各模型平均 MSE"),
            ("exp2/pipeline_summary.csv", PIPELINE_SUMMARY),
            ("exp2/*_results.csv", MODEL_RESULTS),
        ],
    },
    "exp3": {
        "title": "EXP-3 缺失类型：缺失率 0.3 下 Point/Row/Block/Irregular 四种缺失场景",
        "files": [
            ("exp3/exp3_full_results_table.tex", "论文表：四种缺失场景下 18 个模型的完整 MSE/MAE"),
            ("exp3/exp3_publication_data.csv", "上表对应数据"),
            ("exp3/exp3_scenario_mean_rank.pdf", "图：各模型在四种场景下的平均排名"),
            ("exp3/exp3_scenario_mean_rank.png", "同上（位图）"),
            ("exp3/exp3_scenario_mean_rank.csv", "上图对应数据"),
            ("exp3/exp3_*_model_horizon_*.pdf", "图：各数据集上误差随预测步长（1..96）的变化"),
            ("exp3/exp3_*_model_horizon_*.png", "同上（位图）"),
            ("exp3/exp3_*_model_horizon_*_data.csv", "上图对应数据"),
            ("exp3/training_epoch_history.csv", "训练过程：每个 checkpoint 每个 epoch 的训练/验证误差"),
            ("exp3/pipeline_summary.csv", PIPELINE_SUMMARY),
            ("exp3/*_results.csv", MODEL_RESULTS),
        ],
    },
    "exp4": {
        "title": "EXP-4 缺失率敏感性：块状缺失 ratio 0.1/0.3/0.5/0.7",
        "files": [
            ("exp4/exp4_full_results_table.tex", "论文表：各缺失率下 18 个模型的完整 MSE/MAE"),
            ("exp4/exp4_ratio_sensitivity_table.tex", "论文表：各模型误差随缺失率的变化"),
            ("exp4/exp4_family_summary_table.tex", "论文表：两类模型（缺失感知 / SAITS 插补）的平均误差随缺失率变化"),
            ("exp4/exp4_exp5_publication_data.csv", "EXP-4 与 EXP-5 共用的整理数据（imputation_method=zero 的行属于 EXP-5）"),
            ("exp4/training_epoch_history.csv", "训练过程：每个 checkpoint 每个 epoch 的训练/验证误差"),
            ("exp4/pipeline_summary.csv", PIPELINE_SUMMARY),
            ("exp4/*_results.csv", MODEL_RESULTS),
        ],
    },
    "exp5": {
        "title": "EXP-5 补零插补对照：Zero imputation vs SAITS（非缺失感知模型）",
        "files": [
            ("exp5/exp5_zero_imputation_table.tex", "论文表：补零插补下各模型的 MSE/MAE"),
            ("exp4/exp4_exp5_zero_vs_saits_table.tex", "论文表：各缺失率下 Zero/SAITS 的误差倍数"),
            ("exp3/exp3_exp5_block_ratio_0.3_comparison.tex", "论文表：块状缺失 0.3 下 SAITS（EXP-3）与补零（EXP-5）对比"),
            ("exp3/exp3_exp5_block_zero_vs_saits.pdf", "图：块状缺失 0.3 下各模型 Zero/SAITS 误差倍数"),
            ("exp3/exp3_exp5_block_zero_vs_saits.png", "同上（位图）"),
            ("exp3/exp3_exp5_block_zero_vs_saits_ratio.csv", "上图对应数据"),
            ("exp2_exp5_model_comparison.tex", "论文表：无缺失（EXP-2）与补零（EXP-5）对比"),
            ("exp5_zero_imputation_mse.pdf", "图：补零插补下各模型 MSE 随缺失率变化"),
            ("exp5_zero_imputation_mse.png", "同上（位图）"),
            ("exp5_zero_imputation_mae.pdf", "图：补零插补下各模型 MAE 随缺失率变化"),
            ("exp5_zero_imputation_mae.png", "同上（位图）"),
            ("exp5_zero_imputation_four_dataset_average.pdf", "图：四个数据集平均后的补零插补误差"),
            ("exp5_zero_imputation_four_dataset_average.png", "同上（位图）"),
            ("exp5_zero_imputation_multivariate_to_single.tex", "论文表：补零插补下多变量预测单变量（OT）的结果"),
            ("exp5_ms/test_metrics.csv", "多变量预测单变量：每次运行的测试 MSE/MAE 明细"),
            ("exp5_ms/test_metrics_summary.csv", "多变量预测单变量：按模型×缺失率汇总"),
            ("exp5_ms/training_epoch_history.csv", "多变量预测单变量：训练过程每个 epoch 的误差"),
            ("exp5/pipeline_summary.csv", PIPELINE_SUMMARY),
            ("exp5/*_results.csv", MODEL_RESULTS + "（多变量预测多变量）"),
        ],
    },
    "exp6": {
        "title": "EXP-6 真实缺失：PhysioNet2012、Air_Quality、Human_Activity（14 模型 × 2 lookback）",
        "files": [
            ("exp6/exp6_tables.tex", "论文表（6 张）：缺失特征、lookback 96/336 完整结果、两类模型差距、排名一致性与 Spearman"),
            ("exp6/exp6_publication_data.csv", "完整结果表对应数据"),
            ("exp6/exp6_missingness_stats.csv", "三个数据集的缺失特征统计"),
            ("exp6/exp6_family_gap_data.csv", "EXP-3/4/6 两类模型差距对应数据"),
            ("exp6/exp6_rank_consistency_data.csv", "平均排名与 Spearman 对应数据"),
            ("{exp6_history}/training_epoch_history.csv", "训练过程：每个 checkpoint 每个 epoch 的训练/验证误差；重评估不改变训练历史"),
            ("{exp6_raw}/pipeline_summary.csv", PIPELINE_SUMMARY),
            ("{exp6_raw}/*_results.csv", MODEL_RESULTS),
        ],
    },
}


def _latest_exp6_raw() -> str:
    versions = []
    for path in RESULTS.glob("exp6_final_v*"):
        match = re.fullmatch(r"exp6_final_v(\d+)", path.name)
        if match and path.is_dir():
            versions.append((int(match.group(1)), path.name))
    if not versions:
        raise SystemExit("No exp6_final_v* directory found")
    return max(versions)[1]


def _latest_exp6_history() -> str:
    versions = []
    for path in RESULTS.glob("exp6_final_v*"):
        match = re.fullmatch(r"exp6_final_v(\d+)", path.name)
        if match and (path / "training_epoch_history.csv").is_file():
            versions.append((int(match.group(1)), path.name))
    if not versions:
        raise SystemExit("No EXP-6 training_epoch_history.csv found")
    return max(versions)[1]


def main() -> int:
    exp6_raw = _latest_exp6_raw()
    exp6_history = _latest_exp6_history()
    if SUMMARY.exists():
        shutil.rmtree(SUMMARY)
    index_lines = [
        "结果汇总 索引",
        f"生成时间：{datetime.now():%Y-%m-%d %H:%M}",
        "生成脚本：scripts/benchmark/build_results_summary.py（重新运行即可刷新为最新结果）",
        f"EXP-6 原始结果来源：outputs/benchmark_results/{exp6_raw}",
        f"EXP-6 训练历史来源：outputs/benchmark_results/{exp6_history}（重评估不改变训练过程）",
        "未收录：每窗口误差 eval_window_history.csv（数百 MB）、测试/冒烟输出、被替换的旧版本结果。",
        "",
    ]
    total = 0
    for exp, spec in EXPERIMENTS.items():
        target = SUMMARY / exp
        target.mkdir(parents=True)
        index_lines += ["=" * 80, f"{exp}/  {spec['title']}", "=" * 80]
        for pattern, description in spec["files"]:
            matches = sorted(
                RESULTS.glob(
                    pattern.format(exp6_raw=exp6_raw, exp6_history=exp6_history)
                )
            )
            if not matches:
                raise SystemExit(f"Missing expected file(s): {pattern}")
            names = []
            for src in matches:
                if (target / src.name).exists():
                    raise SystemExit(f"Duplicate file name in {exp}: {src.name}")
                shutil.copy2(src, target / src.name)
                names.append(src.name)
            total += len(names)
            if len(names) == 1:
                index_lines.append(f"- {names[0]}\n    {description}")
            else:
                index_lines.append(f"- {pattern.split('/')[-1]}（{len(names)} 个）\n    {description}")
                index_lines += [f"    · {name}" for name in names]
        index_lines.append("")
    from build_cross_experiment_summary import build_outputs

    tables, conclusions = build_outputs(SUMMARY)
    total += 2
    index_lines += [
        "=" * 80,
        "跨实验汇总文件",
        "=" * 80,
        f"- {tables.name}\n    EXP-3--EXP-6 的 11 张关键表格，集中在一个可独立编译的 LaTeX 文档中",
        f"- {conclusions.name}\n    分别总结 EXP-3+5、EXP-4+5、EXP-6 以及 EXP-1--6 的客观结论与适用边界",
        "",
    ]
    (SUMMARY / "索引.txt").write_text("\n".join(index_lines), encoding="utf-8-sig")
    print(f"wrote {total} files to {SUMMARY} (exp6 raw: {exp6_raw})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
