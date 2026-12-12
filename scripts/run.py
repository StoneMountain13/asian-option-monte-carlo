"""模拟实验、快速核对和成稿图表的统一入口。"""
import argparse
from datetime import datetime, timezone
import json
from math import isclose
import os
import time

from src.runtime import ROOT, SINGLE_THREAD_ENV

os.environ.update(SINGLE_THREAD_ENV)
os.environ.setdefault("MPLBACKEND", "Agg")


def check_pricing(model):
    """用同一随机流核对全量与分块算法，不改写实验记录。"""
    from src.pricing import estimate

    full, blocked = (
        estimate(model, method, n=2000, seed=31415, block_size=500)
        for method in ("A", "B")
    )
    for field in ("estimate", "standard_error"):
        if not isclose(full[field], blocked[field], rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Full and blocked MC disagree on {field}")
    print(f"2,000 paths: price={blocked['estimate']:.12f}, SE={blocked['standard_error']:.12f}")


def redraw_figures():
    """从随包记录重绘论文和展示稿使用的四幅图。"""
    from src.integration_artifacts import create_integration_figures
    from src.paper_artifacts import create_paper_figures

    create_paper_figures(ROOT, main_only=True)
    create_integration_figures(ROOT, ("report", "slides"))
    print("Figures written to results/figures/paper and results/figures/slides_zh")


def run_stage(config, stage):
    from src.experiments import run_experiments
    from src.plotting import create_figures

    log = ROOT / "logs/completion.json"
    log.parent.mkdir(exist_ok=True)
    started = time.perf_counter()
    state = {"stage": stage, "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        run_experiments(config, ROOT, stage=stage)
        create_figures(ROOT)
        state.update(state="complete", finished_at=datetime.now(timezone.utc).isoformat(),
                     wall_seconds=time.perf_counter() - started)
    except Exception as error:
        state.update(state="failed", error=str(error), elapsed_seconds=time.perf_counter() - started)
        raise
    finally:
        log.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print("COMPLETE " + json.dumps(state), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["check", "main", "sensitivity", "figures", "all"],
                        default="all", help="快速核对、主实验、敏感性实验、重绘或完整模拟")
    parser.add_argument("--config", default="configs/default.json", help="相对项目根目录的实验配置")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, available[:int(config["resources"]["max_cores"])])

    if args.stage == "check":
        check_pricing(config["model"])
    elif args.stage == "figures":
        redraw_figures()
    else:
        run_stage(config, args.stage)


if __name__ == "__main__":
    main()
