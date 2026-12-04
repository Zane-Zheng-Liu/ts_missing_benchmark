"""Build the EXP-3--EXP-6 key-table document and evidence-based conclusions."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "outputs" / "benchmark_results"
SUMMARY = RESULTS / "结果汇总"

TABLE_SOURCES = [
    (
        "EXP-3: Missing mechanisms at ratio 0.3",
        RESULTS / "exp3" / "exp3_full_results_table.tex",
    ),
    (
        "EXP-3 + EXP-5: Direct/SAITS/Zero under block missingness at ratio 0.3",
        RESULTS / "exp3" / "exp3_exp5_block_ratio_0.3_comparison.tex",
    ),
    (
        "EXP-4 + EXP-5: Missing-ratio sensitivity by model family",
        RESULTS / "exp4" / "exp4_family_summary_table.tex",
    ),
    (
        "EXP-4 + EXP-5: Error inflation of Zero relative to SAITS",
        RESULTS / "exp4" / "exp4_exp5_zero_vs_saits_table.tex",
    ),
    (
        "EXP-6: Naturally missing datasets",
        RESULTS / "exp6" / "exp6_tables.tex",
    ),
]


def _tables(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", text, flags=re.DOTALL)
    if not tables:
        raise RuntimeError(f"No table environments found in {path}")
    return tables


def _key_tables_document() -> str:
    body: list[str] = []
    for heading, path in TABLE_SOURCES:
        body.extend([rf"\section*{{{heading}}}", rf"\textit{{Source: {path.name}}}", r"\par"])
        for table in _tables(path):
            body.extend([table, r"\clearpage"])
    return "\n".join(
        [
            r"\documentclass[9pt]{article}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage[utf8]{inputenc}",
            r"\usepackage[a3paper,landscape,margin=10mm]{geometry}",
            r"\usepackage{booktabs}",
            r"\usepackage{graphicx}",
            r"\usepackage{array}",
            r"\title{EXP-3--EXP-6 Key Results Tables}",
            r"\author{}",
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\section*{Reading guide}",
            (
                "This document collects 11 key tables: the complete EXP-3 results (2), "
                "the EXP-3/EXP-5 block-missing comparison (2), the EXP-4/EXP-5 family "
                "sensitivity and Zero/SAITS comparison (2), and the updated EXP-6 tables (5). "
                "Detailed per-dataset EXP-4 sensitivity tables remain in "
                r"\texttt{exp4/exp4\_ratio\_sensitivity\_table.tex}."
            ),
            r"\clearpage",
            *body,
            r"\end{document}",
            "",
        ]
    )


CONCLUSIONS = """实验结论汇总（EXP-1--EXP-6）
生成依据：结果汇总中的正式结果表及 publication data；EXP-6 使用 exp6_final_v3。

一、EXP-3 + EXP-5：缺失机制与插补方式
1. 在缺失率 0.3 的四种人工缺失机制下，Non-missing-aware + SAITS 的族平均误差均低于 Missing-aware。按 MSE 计算，Missing-aware 相对高 38.3%--55.4%；这说明在本组人工缺失协议中，先插补再预测总体更有利。
2. 缺失机制会影响难度，但没有一种机制对所有模型产生完全相同的影响。Row Missing 对 SAITS 组更不利；模型之间仍存在明显的数据集差异。
3. EXP-5 给出的最强结论不是“某个预测模型最好”，而是输入处理非常关键。在块状缺失率 0.3 下，相同 backbone 使用 Zero 而不是 SAITS 后，几何平均 MSE 为 27.14 倍、MAE 为 5.34 倍；8 个 backbone 全部变差。
4. Zero 的损害具有数据集差异：ETTm1 相对较小，Weather 和 Exchange Rate 极大。因此不能只用一个数据集判断插补方法。
5. EXP-3 中 TimeMixer 的平均排名最好，但不同数据集和缺失机制的局部最优模型并不固定，不能据此声称它在所有条件下都最优。

二、EXP-4 + EXP-5：缺失率敏感性
1. 随块状缺失率从 0.1 增至 0.7，Missing-aware 族的 pooled MSE 增加 22.8%，SAITS 族仅增加 5.8%；人工块状缺失下，SAITS 组对缺失率更稳健。
2. 两族差距随缺失率扩大：按 MSE，Missing-aware 相对 SAITS 的差距由 53.6% 增至 78.3%。这项结论只适用于本实验的人工块状缺失，不应直接外推到自然缺失。
3. Zero 插补会随缺失率升高迅速失效：族平均 MSE 相对 ratio 0.1 增加 3014%；相同 backbone 的 Zero/SAITS 几何平均 MSE 比由 6.75 倍增至 87.92 倍。
4. lookback 336 并非普遍更好。它对 SAITS 组总体有利，但不同模型、数据集和输入协议的方向不完全一致。

三、EXP-6：真实缺失（PhysioNet2012 按 36 个动态临床通道计分）
1. 自然缺失下两类模型的差距远小于人工缺失：所有自然数据合并时，Missing-aware 的 MSE 比 SAITS 组高 5.9%，MAE 高 1.9%。由于 PhysioNet 的 MSE 数值较大，跨数据集原始均值会受它影响，应同时查看逐数据集结果和平均排名。
2. 结果具有明显的数据集依赖性。Air Quality 上 SAITS 组的 MSE 优势为 11.9%，PhysioNet 为 5.3%；Human Activity 则由 Missing-aware 反超 2.6%（MAE 反超 12.7%）。
3. Human Activity 的缺失来自传感器轮流上报：几乎每个时间点仅一个传感器的三轴有值。它更接近异步采样，而不是随机丢失；SAITS 需要补出大量未实际采集的传感器值，因此直接利用 mask 的模型更有优势。
4. 缺失率本身不能解释哪一族更好。PhysioNet 动态通道缺失率 79.6%，高于 Human Activity 的 75.0%，但前者仍由 SAITS 组占优；缺失结构比单一缺失率更重要。
5. 六个“数据集 × lookback”条件的 MSE 第一名分别为 DLinear、TimeMixer、DLinear、PatchTST、TimePerceiver、MOSES，没有模型赢得所有条件。整体平均排名靠前的是 SEMPO（4.50）、iTransformer（4.83）和 TimeMixer（5.83），应表述为“较稳健”，而不是“显著优于全部模型”。
6. EXP-6 排名与 EXP-3、EXP-4 的整体 Spearman 相关分别为 0.86 和 0.80（均 p<0.01），说明人工缺失实验对整体排序有较强参考价值；但 Human Activity 的相关仅为 -0.16 和 -0.21，说明这种迁移并非对每个数据集都成立。
7. lookback 由 96 增至 336 后，Missing-aware 族平均 MSE 改善 6.6%，SAITS 族改善 2.8%。这与 EXP-3/4 中 Missing-aware 总体变差的现象相反，因此“更长历史对某一类模型一定有利/有害”不成立。
8. S4M 在 EXP-6 以及前面实验中排名靠后，但当前证据只能说明“官方默认超参数在本协议下表现较差”。训练历史显示其常在第 1--2 个 epoch 后验证误差恶化，存在明显过拟合；未做公平的超参数搜索前，不能把差表现完全归因于模型结构。

四、EXP-1--EXP-6 的综合结论
1. 没有永远最优的预测模型。模型排名受到数据集、缺失机制、缺失率、输入处理和 lookback 的共同影响；更可靠的结论是识别稳定靠前的候选模型，并在目标数据上验证。
2. 插补策略往往比选择具体 forecasting backbone 更重要。EXP-1 中 SAITS 的平均 MAE 排名最好、整体排名稳定，但 BRITS 的平均 MSE略低；说明也不存在唯一最优插补器。EXP-5 则明确表明，简单补零会掩盖 backbone 的真实性能。
3. “SAITS + Non-missing-aware 优于 Missing-aware”在人工缺失下非常稳定，但在自然缺失下优势显著缩小，并在 Human Activity 上反转。论文结论应限定适用范围，而不是泛化为普遍规律。
4. 人工缺失实验仍然有价值：EXP-6 的整体排名与 EXP-3/4 高度相关；但自然缺失还能暴露人工机制无法覆盖的异步采样和结构化缺失。
5. 缺失率不是充分描述。相同或更高的缺失率可以产生相反的家族优势；应同时报告缺失段长度、通道异质性、全缺失行比例和采集机制。
6. lookback 不是越长越好，也不是越短越好。其作用随模型族和数据分布改变，应作为需要验证的超参数，而不是固定结论。
7. 目前没有置信区间、重复随机种子或模型间显著性检验，因此不能使用“统计显著优于其他模型”的措辞。可以报告平均排名、获胜条件和 Spearman 排名相关，但应避免把很小的数值差距解释成确定优势。
"""


def build_outputs(output_dir: Path = SUMMARY) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = output_dir / "EXP3-EXP6关键表格汇总.tex"
    conclusions = output_dir / "实验结论汇总.txt"
    tables.write_text(_key_tables_document(), encoding="utf-8")
    conclusions.write_text(CONCLUSIONS, encoding="utf-8-sig")
    return tables, conclusions


def main() -> int:
    for path in build_outputs():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
