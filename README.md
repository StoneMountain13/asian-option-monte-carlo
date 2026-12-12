# 离散算术亚式期权的定价与计算精度

学号 **2026001426**。个人项目，负责定价实现、实验分析、论文和课堂汇报。

以沪铜均价看涨期权为例，用 Monte Carlo（MC）估计权利金，用一维递推积分核对价格。实验比较全量与分块实现、串行与多进程，以及普通 MC 和随机化 Sobol 在相同路径数下的精度与耗时。

## 项目结构

| 位置 | 内容 |
|---|---|
| `report.pdf`、`slides.pdf` | 中文论文与课堂展示 |
| `scripts/` | 实验入口、工作进程、依赖版本及 `src/` 下的定价与绘图模块 |
| `configs/` | 模拟参数、三个沪铜案例的标定参数、积分与取样配置 |
| `results/raw/` | 主要实验的逐次记录、汇总表和运行环境 |

## 安装与快速复现

以下命令从解压后的项目根目录执行。实验环境为 Linux、Python 3.10.19。完整并行对照需要六个可用 CPU 核。绘制中文图表需要 Fontconfig 和 Noto Sans CJK SC 字体，也可以用环境变量 `SLIDES_CJK_FONT` 指定简体中文字体文件。

```bash
python -m pip install -r scripts/requirements.txt
python -B scripts/run.py --stage figures
```

绘图命令直接读取随包记录。论文图 1 至图 3 写入 `results/figures/paper/`，第 8 页的 CU2506 对照图写入 `results/figures/slides_zh/`。

下面用同一组 2,000 条路径核对全量与分块估价，并检查两个标准误的差异。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B - <<'PY'
from math import isclose
from scripts.src.pricing import estimate

model = dict(s0=100, strike=100, rate=0.03, sigma=0.2, maturity=1, steps=52)
a, b = (estimate(model, method, n=2000, seed=31415, block_size=500)
        for method in ("A", "B"))
for field in ("estimate", "standard_error"):
    assert isclose(a[field], b[field], rel_tol=0, abs_tol=1e-12), field
print(b["estimate"], b["standard_error"])
PY
```

## 复现实验

在项目副本中依次运行以下入口。主实验会复用已经完成的记录。如需重新计时，先在副本中将 `results/raw/runs.csv` 移到输出目录之外。各入口将结果写回该副本的 `results/raw/`。

```bash
python -B scripts/run.py --stage all
python -B scripts/run_parallel.py
python -B scripts/run_real_data.py
python -B scripts/run_integration_comparison.py
python -B scripts/run.py --stage figures
```

- 主实验用相同的正式随机流比较全量、分块和几何控制变量估价。并行对照让同一批路径分别在单核和多核上运行。
- 沪铜实验用随包的 `configs/real_cases.json` 复现估价。独立参考价、重复估价和计时记录见 `results/raw/real_*.csv`。
- 取样对照使用 `configs/integration_comparison.json`。积分细化记录见 `quadrature_runs.csv`，单观察日校验和参考价见 `integration_metadata.json`。每个路径规模和估价配置独立重复 30 次，结果见 `sampling_runs.csv` 和 `sampling_summary.csv`。
- 论文和展示中的降幅均由未舍入的记录计算。内存降幅以同路径数的全量实现为基准。Sobol 的误差和耗时分别与相同案例、相同路径数、相同控制变量设置的普通 MC 比较。

## 数据与参考资料

沪铜数据取自 RQData 的 CU2106、CU2306、CU2506 日结算价。使用相应年份 3 月 31 日及此前 60 个交易日的结算价估计波动率，随后 21 个交易日的均价仅用于计算事后赔付。完整日行情可通过有权限的 [RQData 日行情接口](https://www.ricequant.com/doc/rqdata/python/generic-api.html) 获取。若要重新标定参数，准备按交易日命名的 Parquet 文件（如 `2025-03-31.parquet`），提供 `order_book_id`、`date` 和 `settlement` 三列。原实验使用 PyArrow 23.0.1 读取行情。

```bash
python -B scripts/run_real_data.py --prepare-only --data-root /path/to/rqdata/daily-settlements
```

几何控制变量参考 Kemna 和 Vorst（1990）及 QuantLib 的 AsianOption 示例，分块方差合并参考 Chan、Golub 和 LeVeque（1983）。其余数值方法的文献见论文末页。路径模拟、解析价格、控制系数及递推积分由本项目实现。NumPy 和 SciPy 提供数组运算、概率分布函数、求积节点、样条插值与 Sobol 点。

## AI 使用

使用 ChatGPT（Codex）辅助代码编写。用小规模对照及相同路径的串行、并行实验核对价格和标准误，并将报告数值与实验记录逐项核对。

## 提交版本

[StoneMountain13/asian-option-monte-carlo](https://github.com/StoneMountain13/asian-option-monte-carlo)

提交包版本：`$Format:%H$`。
