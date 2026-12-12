"""从原始汇总计算同一案例、相同路径数和相同控制变量条件下的相对变化。"""
from math import floor, log10
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .slide_figures import _cjk_family, _save

CASE_NAMES = {"simulation": "模拟基准", "CU2106": "CU2106",
              "CU2306": "CU2306", "CU2506": "CU2506"}
LABELS = {("pseudo", 0): "普通 MC", ("pseudo", 1): "MC＋控制变量",
          ("sobol", 0): "Sobol RQMC", ("sobol", 1): "RQMC＋控制变量"}


def sampling_changes(records):
    """配对后分别计算误差降幅和耗时增幅，分母均为对应的普通 MC。"""
    pairs = records.set_index(["case", "n", "control", "sampler"]).unstack("sampler")
    if pairs.isna().any().any():
        raise ValueError("Missing paired MC or Sobol results")
    error, time = pairs["rmse"], pairs["median_seconds"]
    return pd.DataFrame({
        "reduction": 1 - error["sobol"] / error["pseudo"],
        "overhead": time["sobol"] / time["pseudo"] - 1,
    })


def create_integration_figures(root, targets):
    records = pd.read_csv(root / "results/raw/sampling_summary.csv", float_precision="round_trip")
    changes = sampling_changes(records)
    sizes = sorted(records.n.unique())
    style = {"font.family": _cjk_family(root), "font.size": 9,
             "axes.spines.top": False, "axes.spines.right": False,
             "axes.axisbelow": True, "legend.frameon": False,
             "axes.unicode_minus": False, "pdf.fonttype": 3}

    def draw(ax, group, column, labels, annotate=False):
        x = np.arange(len(labels))
        for control, label, color in ((0, "直接平均赔付", "#286E9A"), (1, "使用控制变量", "#AE0B2A")):
            values = group.xs(control, level="control").reindex(labels)[column]
            bars = ax.bar(x + (control - 0.5) * .36, values, width=.34, color=color, label=label)
            if annotate:
                ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4, fontsize=11)
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.axhline(0, linewidth=.6, color="#888888")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(x, [CASE_NAMES.get(c, f"{c:,}" if isinstance(c, int) else str(c)) for c in labels])

    with plt.rc_context(style):
        if "report" in targets:
            fig, axes = plt.subplots(2, len(sizes), sharey="row", sharex="col", squeeze=False,
                                     figsize=(7.1, 4.25), layout="constrained")
            for index, n in enumerate(sizes):
                group = changes.xs(n, level="n")
                draw(axes[0, index], group, "reduction", list(CASE_NAMES))
                draw(axes[1, index], group, "overhead", list(CASE_NAMES))
                axes[0, index].set_title(f"{n:,} 条正式路径", fontsize=10)
            axes[0, 0].set_ylabel("RMSE 降幅")
            axes[1, 0].set_ylabel("耗时增幅")
            axes[0, 0].set_ylim(min(0, 1.15 * changes.reduction.min()), 1)
            axes[1, 0].set_ylim(min(0, 1.15 * changes.overhead.min()), max(.4, 1.12 * changes.overhead.max()))
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside upper center", ncol=2)
            target = root / "results/figures/paper"
            target.mkdir(parents=True, exist_ok=True)
            _save(fig, target / "sampling_comparison.pdf")
        if "slides" in targets:
            group = changes.xs("CU2506", level="case")
            fig, ax = plt.subplots(figsize=(6.25, 3.45), layout="constrained")
            draw(ax, group, "reduction", [int(n) for n in sizes], annotate=True)
            ax.set_xlabel("正式路径数", fontsize=11)
            ax.set_ylabel("RMSE 降幅", fontsize=11)
            ax.set_ylim(min(0, 1.15 * group.reduction.min()), 1.04)
            ax.tick_params(labelsize=10)
            fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=10)
            target = root / "results/figures/slides_zh"
            target.mkdir(parents=True, exist_ok=True)
            _save(fig, target / "sampling_comparison.pdf")


def integration_values(root, read_csv, table):
    metadata = json.loads((root / "results/raw/integration_metadata.json").read_text())
    old = {row["contract"]: row for row in read_csv("real_references.csv")}
    refs = metadata["references"]
    records = pd.read_csv(root / "results/raw/sampling_summary.csv", float_precision="round_trip")
    changes = sampling_changes(records)
    finest = {row["case"]: row for row in read_csv("quadrature_runs.csv")}
    n = int(records.n.max())

    def scientific(value):
        if value == 0 or abs(value) >= 0.001:
            return f"{value:.4g}"
        exponent = floor(log10(abs(value)))
        return r"\ensuremath{" + f"{value / 10**exponent:.2f}" + r"\times10^{" + str(exponent) + "}}"

    def percent(value):
        return f"{100 * value:.1f}" + r"\%"

    def report_row(case):
        ref = refs[case]
        return [CASE_NAMES[case], f"{ref['quadrature_price']:.6f}",
                f"{float(old[case]['estimate']):.6f}" if case in old else r"\textemdash",
                scientific(ref["last_refinement_change"]),
                f"{1000 * float(finest[case]['median_seconds']):.1f}"]

    differences = [abs(row["old_mc_gap"]) / row["old_mc_se"] for row in refs.values()
                   if row["old_mc_se"] is not None]
    # 以未舍入的 RMSE 筛选达标方案，再将实测值表示为门槛的百分比。
    cu = records.loc[records.case.eq("CU2506")]
    choice_rows = []
    for target in (0.020, 0.010, 0.005):
        qualifying = cu.loc[cu.rmse.le(target)]
        if qualifying.empty:
            choice_rows.append([f"{target:.3f}", "未达标", "", "", ""])
            continue
        shortest = qualifying.loc[qualifying.median_seconds.idxmin()]
        choice_rows.append([
            f"{target:.3f}", LABELS[shortest.sampler, shortest.control], f"{shortest.n:,}",
            percent(shortest.rmse / target), f"{1000*shortest.median_seconds:.2f}",
        ])

    memory = {row["method"]: float(row["median_peak_rss_mib"])
              for row in read_csv("main_summary.csv") if int(row["n"]) == 1_000_000}
    copper = {(row["method"], int(row["n"])): float(row["rmse"])
              for row in read_csv("real_summary.csv") if row["contract"] == "CU2506"}
    cu_control = changes.loc[("CU2506", n, 1)]
    cu_plain = changes.loc[("CU2506", n, 0)]
    controlled = changes.xs((n, 1), level=("n", "control")).reduction
    direct = changes.xs((n, 0), level=("n", "control")).reduction
    controlled_time = cu.loc[cu.n.eq(n) & cu.control.eq(1)].set_index("sampler").median_seconds
    return {
        "MemoryReduction": percent(1 - memory["B"] / memory["A"]),
        "MemoryShare": percent(memory["B"] / memory["A"]),
        "CuCrossReduction": percent(1 - copper["C", 10_000] / copper["B", 1_000_000]),
        "CuChoiceTable": table(
            "@{}llrrr@{}", ["RMSE 上限", "耗时最短的达标配置", "正式路径", "实测值占上限", "毫秒"],
            choice_rows,
        ),
        "QuadTable": table("@{}lrrrr@{}", ["案例", "递推积分", "模拟参考价", "末档变化量", "积分耗时（毫秒）"],
                           [report_row(case) for case in CASE_NAMES]),
        "QuadTableForSlides": table("@{}lrr@{}", ["合约", "递推积分", "2 亿路径 MC"],
                                    [report_row(case)[:3] for case in tuple(CASE_NAMES)[1:]]),
        "QuadMaxDifferenceSE": f"{max(differences):.2f}",
        "QuadVerified": str(sum(ref["verified"] for ref in refs.values())),
        "QuadReferenceExample": f"{refs['CU2506']['quadrature_price']:.6f}",
        "SobolPaths": f"{n:,}",
        "CuPlainReduction": percent(cu_plain.reduction),
        "CuControlReduction": percent(cu_control.reduction),
        "CuControlOverhead": percent(cu_control.overhead),
        "CuTimeTable": table(
            "@{}lrr@{}", ["正式路径数", "RMSE 降幅", "耗时增幅"],
            [[f"{size:,}", percent(row.reduction), percent(row.overhead)]
             for size, row in changes.xs(("CU2506", 1), level=("case", "control")).iterrows()],
        ),
        "SobolCuPseudoControlTime": f"{1000*controlled_time['pseudo']:.2f}",
        "SobolCuSobolControlTime": f"{1000*controlled_time['sobol']:.2f}",
        "SobolGainPlain": f"{percent(direct.min())} 至 {percent(direct.max())}",
        "SobolGainControl": f"{percent(controlled.min())} 至 {percent(controlled.max())}",
        "NewExperimentMinutes": f"{metadata['seconds']/60:.2f}",
    }
