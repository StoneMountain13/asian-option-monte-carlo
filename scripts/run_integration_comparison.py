"""用同一合约比较递推积分、伪随机和随机化 Sobol 的估价。"""
import csv
import json
import math
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

# 单核计时在 NumPy 和 SciPy 加载前固定数值库的线程数。
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.special import ndtri
from scipy.stats import qmc

from src.integration import integration_price
from src.pricing import _fit_control, _merge_moments, _payoffs, geometric_price

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write_csv(name, rows):
    with (RAW / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class SobolNormals:
    """在同一条打乱的 Sobol 序列上逐块取点，每批正式总点数为 2 的幂。"""

    def __init__(self, steps, seed):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 37]))
        self.engine = qmc.Sobol(d=steps, scramble=True, bits=32, rng=rng)

    def standard_normal(self, shape):
        points = self.engine.random(shape[0])
        # 避免端点进入正态分位数的无穷处。
        points[points == 0] = 2.0**-33
        return ndtri(points, out=points)


def sampled_price(model, n, seed, sampling, control, block, pilot):
    if sampling == "sobol":
        rng = SobolNormals(model["steps"], seed)
    else:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 11]))
    if control:
        beta, _ = _fit_control(model, seed, pilot)
        control_mean = geometric_price(model)
    count, mean, m2 = 0, 0.0, 0.0
    while count < n:
        y, g = _payoffs(rng, min(block, n - count), model, control)
        if control:
            y -= beta * (g - control_mean)
        count, mean, m2 = _merge_moments(count, mean, m2, y)
    return mean


def analytic_single(model):
    step = dict(model, steps=1)
    f0, k, rate = (step[key] for key in ("s0", "strike", "rate"))
    t = step["maturity"]
    forward = f0 * math.exp(step.get("drift", rate) * t)
    scale = step["sigma"] * math.sqrt(t)
    d1 = math.log(forward / k) / scale + scale / 2
    cdf = lambda z: math.erfc(-z / math.sqrt(2)) / 2
    analytical = math.exp(-rate * t) * (forward * cdf(d1) - k * cdf(d1 - scale))
    error = abs(integration_price(step, 256, 16) - analytical)
    if error > 1e-10 * max(1, analytical):
        raise RuntimeError("The one-observation analytical check failed")
    return error


def timed_call(fn, repeats):
    seconds = []
    for _ in range(repeats):
        start = perf_counter()
        price = fn()
        seconds.append(perf_counter() - start)
    return price, seconds


def integration_runs(cases, old_refs, settings):
    rows, references, checks = [], {}, {}
    for name, model in cases.items():
        checks[name] = analytic_single(model)
        measurements = []
        for level in settings["quadrature"]:
            grid, nodes, width = level
            price_fn = lambda: integration_price(model, grid, nodes, width)
            price_fn()
            price, times = timed_call(price_fn, settings["timing_repeats"])
            measurements.append(price)
            rows.append({"case": name, "grid": grid, "nodes": nodes, "tail_width": width,
                         "price": price, "median_seconds": median(times),
                         **{f"time_{i + 1}_seconds": t for i, t in enumerate(times)}})
        price = measurements[-1]
        grid_change = max(abs(price - p) for p in measurements[-3:-1])
        other = old_refs.get(name)
        if other is None:
            gap, old_se = None, None
            verified = grid_change < 1e-6
        else:
            gap = price - float(other["estimate"])
            old_se = float(other["standard_error"])
            verified = grid_change <= old_se / 2 and abs(gap) <= 4 * old_se + grid_change
        # 真实案例还可使用既有独立参考价。合成基准需先通过网格收敛检查。
        if not verified and other is None:
            raise RuntimeError(f"{name}: refine quadrature before using its price as a reference")
        references[name] = {"price": price if verified else float(other["estimate"]),
                            "source": "quadrature" if verified else "200m_control_mc",
                            "quadrature_price": price, "last_refinement_change": grid_change,
                            "old_mc_gap": gap, "old_mc_se": old_se, "verified": verified}
        print(f"{name}: quadrature {price:.10f}, refinement {grid_change:.3g}, "
              f"200m gap {gap!s}, verified={verified}", flush=True)
    return rows, references, checks


def sampling_runs(cases, settings):
    rows = []
    methods = (("pseudo", False), ("pseudo", True), ("sobol", False), ("sobol", True))
    repeats = settings["timing_repeats"]
    block, pilot = settings["block_size"], settings["pilot_paths"]
    for name, model in cases.items():
        for n in settings["path_counts"]:
            if n < block or n % block or n & (n - 1):
                raise ValueError("Path counts must be powers of two and multiples of the block size")
            for sampler, control in methods:
                sampled_price(model, block, 2021, sampler, control, block, pilot)
            for index, seed in enumerate(range(settings["first_seed"], settings["first_seed"] + settings["seeds"])):
                # 轮换执行顺序以减少计时顺序的影响。
                order = methods[index % len(methods):] + methods[:index % len(methods)]
                for sampler, control in order:
                    fn = lambda: sampled_price(model, n, seed, sampler, control, block, pilot)
                    price, times = timed_call(fn, repeats)
                    rows.append({"case": name, "n": n, "seed": seed, "sampler": sampler,
                                 "control": int(control), "price": price, "median_seconds": median(times),
                                 **{f"time_{i + 1}_seconds": t for i, t in enumerate(times)}})
        print(f"{name}: all sampling comparisons completed.", flush=True)
    return rows


def summarize(rows, references):
    groups = {}
    for row in rows:
        key = (row["case"], row["n"], row["sampler"], row["control"])
        groups.setdefault(key, []).append(row)
    result = []
    for (case, n, sampler, control), items in sorted(groups.items()):
        ref = references[case]
        errors = np.array([row["price"] for row in items]) - ref["price"]
        result.append({"case": case, "n": n, "sampler": sampler, "control": control,
                       "reference_price": ref["price"], "reference_source": ref["source"],
                       "rmse": float(np.sqrt(np.mean(errors**2))),
                       "across_seed_sd": float(errors.std(ddof=1)), "mean_error": float(errors.mean()),
                       "median_seconds": median(row["median_seconds"] for row in items),
                       "seeds": len(items)})
    return result


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    start = perf_counter()
    settings = read_json("configs/integration_comparison.json")
    cases = {"simulation": read_json("configs/default.json")["model"]}
    cases.update((case["contract"], case["model"]) for case in read_json("configs/real_cases.json"))
    with (RAW / "real_references.csv").open(encoding="utf-8") as handle:
        old_refs = {row["contract"]: row for row in csv.DictReader(handle)}
    quadrature, references, checks = integration_runs(cases, old_refs, settings)
    write_csv("quadrature_runs.csv", quadrature)
    rows = sampling_runs(cases, settings)
    write_csv("sampling_runs.csv", rows)
    write_csv("sampling_summary.csv", summarize(rows, references))
    metadata = {"references": references, "single_observation_errors": checks,
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                "cpu_affinity": sorted(os.sched_getaffinity(0)), "threads": 1,
                "seconds": perf_counter() - start}
    (RAW / "integration_metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"New comparisons complete in {metadata['seconds']:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
