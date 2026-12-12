"""使用沪铜单合约的日结算价标定亚式期权，并比较估价误差和耗时。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import date
import json
from math import erfc, exp, fsum, log, sqrt
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

# 本进程和派生进程均使用单线程数值库。
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from run_parallel import _aggregate, _block_statistics
from src.pricing import _fit_control, estimate, geometric_price

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ROOT / "configs/real_cases.json"
RAW = ROOT / "results/raw"
CASES = (("CU2106", "2021-03-31"), ("CU2306", "2023-03-31"), ("CU2506", "2025-03-31"))
PARALLEL_CASE = "CU2506"
SIZES = (100_000, 1_000_000)
TIMING_SEEDS = range(2026, 2031)
ERROR_SEEDS = range(2040, 2070)
ERROR_CONFIGS = (("B", 100_000), ("B", 1_000_000), ("C", 10_000),
                 ("C", 100_000), ("C", 1_000_000))
TIMING_CONFIGS = tuple((method, n) for n in SIZES for method in "ABC") + (("C", 10_000),)
PILOT = 5_000
BLOCK = 20_000
LOOKBACK = 60
OBSERVATIONS = 21
REPEATS = 3
MIN_TIMING_SECONDS = 0.2
REFERENCE_BATCH = 100_000_000


def prepare_cases(root):
    import pyarrow.parquet as pq

    # 行情按交易日分文件。取统一交易日历上的连续窗口，并逐日核对合约。
    sessions = sorted((date.fromisoformat(f.stem).isoformat(), f)
                      for f in root.glob("????-??-??.parquet"))
    dates = [day for day, _ in sessions]
    cases = []
    for contract, valuation_date in CASES:
        offset = dates.index(valuation_date)
        windows = sessions[offset - LOOKBACK:offset + OBSERVATIONS + 1]
        if offset < LOOKBACK or len(windows) != LOOKBACK + OBSERVATIONS + 1:
            raise ValueError(f"{contract}: data does not cover both windows")
        settlements = []
        for day, filename in windows:
            prices = pq.ParquetFile(filename).read(
                columns=["order_book_id", "date", "settlement"], use_threads=False,
            )
            rows = [row for row in prices.to_pylist() if row["order_book_id"] == contract]
            if len(rows) != 1 or str(rows[0]["date"])[:10] != day:
                raise ValueError(f"{contract}: expected one settlement on {day}")
            price = rows[0]["settlement"]
            if price is None or not np.isfinite(price) or price <= 0:
                raise ValueError(f"{contract}: invalid settlement on {day}")
            settlements.append(float(price))
        calibration = np.asarray(settlements[:LOOKBACK + 1])
        f0 = float(calibration[-1])
        sigma = float(np.diff(np.log(calibration)).std(ddof=1) * sqrt(252))
        if sigma <= 0:
            raise ValueError(f"{contract}: the estimated volatility must be positive")
        # 估值后的观测仅用于计算案例中的实际均价和到期赔付。
        observed_average = fsum(settlements[LOOKBACK + 1:]) / OBSERVATIONS
        cases.append({
            "contract": contract, "valuation_date": valuation_date,
            "calibration_start": windows[0][0], "calibration_returns": LOOKBACK,
            "first_observation": windows[LOOKBACK + 1][0],
            "last_observation": windows[-1][0],
            "observed_average": observed_average,
            "observed_payoff": max(observed_average - f0, 0.0),
            "model": {"s0": f0, "strike": f0, "sigma": sigma, "rate": 0.02,
                      "drift": 0.0, "steps": OBSERVATIONS, "maturity": OBSERVATIONS / 252},
        })
    return cases


def write_csv(name, rows):
    with (RAW / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def dispatch_on(cpus):
    original = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, cpus)
        if len(cpus) == 1:
            yield map, 0.0
        else:
            started = perf_counter()
            with mp.get_context("spawn").Pool(len(cpus)) as pool:
                yield pool.map, perf_counter() - started
    finally:
        os.sched_setaffinity(0, original)


def control_blocks(dispatch, model, n, stream, beta, known_g):
    counts = [min(BLOCK, n - start) for start in range(0, n, BLOCK)]
    jobs = [(count, model, seed, beta, known_g)
            for count, seed in zip(counts, stream.spawn(len(counts)))]
    return list(dispatch(_block_statistics, jobs))


def black_check(case):
    # 只有到期日一个观察点时，算术和几何赔付相等，可与 Black–76 对照。
    model = dict(case["model"], steps=1)
    f0, strike, rate = (model[key] for key in ("s0", "strike", "rate"))
    scale = model["sigma"] * sqrt(model["maturity"])
    d1 = log(f0 / strike) / scale + scale / 2
    d2 = d1 - scale
    theoretical = exp(-rate * model["maturity"]) * (
        f0 * erfc(-d1 / sqrt(2)) / 2 - strike * erfc(-d2 / sqrt(2)) / 2
    )
    run = estimate(model, "C", BLOCK, 91000, block_size=BLOCK, pilot_n=PILOT)
    error = abs(run["estimate"] - theoretical)
    if error > 1e-10 * max(1.0, theoretical) or run["standard_error"] > 1e-10:
        raise RuntimeError("Single-observation estimate does not agree with Black–76")
    return {"contract": case["contract"], "analytic": theoretical,
            "estimate": run["estimate"], "absolute_error": error,
            "standard_error": run["standard_error"]}


def accuracy_runs(cases, cpu):
    rows = []
    with dispatch_on([cpu]):
        for case in cases:
            for method, n in ERROR_CONFIGS:
                for seed in ERROR_SEEDS:
                    run = estimate(case["model"], method, n, seed, BLOCK, PILOT)
                    rows.append({"contract": case["contract"], "method": method, "n": n,
                                 "seed": seed, **run})
            print(f"{case['contract']}: {len(ERROR_SEEDS)} precision seeds completed.", flush=True)
    return rows


def reference_prices(cases, accuracy, cpus):
    rows = []
    with dispatch_on(cpus) as (dispatch, _):
        for seed, case in enumerate(cases, 91001):
            model = case["model"]
            contract = case["contract"]
            target = 0.1 * median(
                row["standard_error"] for row in accuracy
                if row["contract"] == contract and row["method"] == "C" and row["n"] == SIZES[-1]
            )
            started = perf_counter()
            beta, zero_variance = _fit_control(model, seed, PILOT)
            if zero_variance:
                raise RuntimeError(f"{contract}: reference pilot has zero variance")
            known_g = geometric_price(model)
            stream = np.random.SeedSequence([seed, 11])
            blocks = control_blocks(dispatch, model, REFERENCE_BATCH, stream, beta, known_g)
            n, price, standard_error = _aggregate(blocks)
            if standard_error > target:
                # 延续同一独立参考随机流和控制系数，并保留第一批统计量。
                blocks.extend(control_blocks(
                    dispatch, model, REFERENCE_BATCH, stream, beta, known_g
                ))
                n, price, standard_error = _aggregate(blocks)
            rows.append({
                "contract": contract, "seed": seed, "n": n, "estimate": price,
                "standard_error": standard_error, "target_standard_error": target,
                "target_reached": standard_error <= target, "beta": beta,
                "ci_low": price - 1.96 * standard_error, "ci_high": price + 1.96 * standard_error,
                "wall_seconds": perf_counter() - started, "workers": len(cpus),
            })
            print(f"{contract}: reference n={n:,}, SE={standard_error:.6g}.", flush=True)
    return rows


def serial_timings(cases):
    rows = []
    for case in cases:
        for seed_index, seed in enumerate(TIMING_SEEDS):
            for repeat in range(1, REPEATS + 1):
                # 轮换测量顺序，各配置在全新进程中独立记录峰值 RSS。
                shift = (seed_index + repeat - 1) % len(TIMING_CONFIGS)
                order = TIMING_CONFIGS[shift:] + TIMING_CONFIGS[:shift]
                for method, n in order:
                    task = {"contract": case["contract"], "model": case["model"],
                            "method": method, "n": n, "seed": seed, "repeat": repeat,
                            "block_size": BLOCK, "pilot_n": PILOT, "min_seconds": MIN_TIMING_SECONDS}
                    output = subprocess.check_output(
                        [sys.executable, "-B", str(Path(__file__).with_name("worker.py")), "--task-json",
                         json.dumps(task)],
                        cwd=ROOT, text=True,
                    )
                    row = json.loads(output)
                    row["cpu_affinity"] = " ".join(map(str, row["cpu_affinity"]))
                    rows.append(row)
        print(f"{case['contract']}: serial timings completed.", flush=True)
    return rows


def parallel_run(dispatch, model, n, seed):
    start = perf_counter()
    beta, _ = _fit_control(model, seed, PILOT)
    known_g = geometric_price(model)
    pilot_seconds = perf_counter() - start
    stream = np.random.SeedSequence([seed, 11])
    count, price, standard_error = _aggregate(
        control_blocks(dispatch, model, n, stream, beta, known_g)
    )
    return {"n": count, "estimate": price, "standard_error": standard_error,
            "beta": beta, "pilot_seconds": pilot_seconds,
            "wall_seconds": perf_counter() - start}


def parallel_timings(case, cpus):
    rows = []
    for workers in (1, 2, 4, 6):
        with dispatch_on(cpus[:workers]) as (dispatch, pool_seconds):
            for n in SIZES:
                started = perf_counter()
                parallel_run(dispatch, case["model"], n, 2025)
                warmup = perf_counter() - started
                for repeat in range(1, REPEATS + 1):
                    total = 0.0
                    iterations = 0
                    pilot_total = 0.0
                    while total < MIN_TIMING_SECONDS:
                        run = parallel_run(dispatch, case["model"], n, 2026)
                        total += run["wall_seconds"]
                        pilot_total += run["pilot_seconds"]
                        iterations += 1
                    run["wall_seconds"] = total / iterations
                    run["pilot_seconds"] = pilot_total / iterations
                    rows.append({"contract": case["contract"], "workers": workers, "repeat": repeat,
                                 "seed": 2026, "block_size": BLOCK, "pilot_paths": PILOT,
                                 "pool_create_seconds": pool_seconds, "warmup_seconds": warmup,
                                 "internal_repeats": iterations,
                                 "cpu_affinity": " ".join(map(str, cpus[:workers])), **run})
    for n in SIZES:
        matched = [row for row in rows if row["n"] == n]
        for row in matched:
            if any(abs(row[key] - matched[0][key]) > 1e-12
                   for key in ("estimate", "standard_error", "beta")):
                raise RuntimeError("Core counts disagree on the same paths")
    return rows


def summarize(cases, accuracy, references, timings):
    rows = []
    for case, reference in zip(cases, references):
        contract = case["contract"]
        for method, n in ERROR_CONFIGS:
            samples = [row for row in accuracy
                       if (row["contract"], row["method"], row["n"]) == (contract, method, n)]
            measures = [row for row in timings
                        if (row["contract"], row["method"], row["n"]) == (contract, method, n)]
            errors = [row["estimate"] - reference["estimate"] for row in samples]
            rows.append({
                "contract": contract, "method": method, "n": n, "independent_seeds": len(samples),
                "rmse": sqrt(fsum(error * error for error in errors) / len(errors)),
                "mean_absolute_error": fsum(abs(error) for error in errors) / len(errors),
                "median_standard_error": median(row["standard_error"] for row in samples),
                "median_wall_seconds": median(row["wall_seconds"] for row in measures),
                "median_peak_rss_mib": median(row["peak_rss_mib"] for row in measures),
                "reference_estimate": reference["estimate"],
                "reference_standard_error": reference["standard_error"],
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="RQData 日线 Parquet 文件目录")
    parser.add_argument("--prepare-only", action="store_true", help="只从日线行情生成标定参数")
    args = parser.parse_args()
    if args.prepare_only and args.data_root is None:
        parser.error("--prepare-only requires --data-root")
    started = perf_counter()
    if args.data_root is not None:
        cases = prepare_cases(args.data_root)
        PARAMETERS.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        cases = json.loads(PARAMETERS.read_text(encoding="utf-8"))
    print("Three dated copper futures cases ready.", flush=True)
    if args.prepare_only:
        return
    cpus = sorted(os.sched_getaffinity(0))[:6]
    if len(cpus) < 6:
        raise RuntimeError("Six available CPU cores are required for the 1–6 core experiment")
    os.sched_setaffinity(0, cpus)
    RAW.mkdir(parents=True, exist_ok=True)
    check = black_check(cases[-1])
    accuracy = accuracy_runs(cases, cpus[0])
    write_csv("real_estimates.csv", accuracy)
    references = reference_prices(cases, accuracy, cpus)
    write_csv("real_references.csv", references)
    timings = serial_timings(cases)
    write_csv("real_timing_runs.csv", timings)
    representative = next(case for case in cases if case["contract"] == PARALLEL_CASE)
    parallel = parallel_timings(representative, cpus)
    write_csv("real_parallel_runs.csv", parallel)
    write_csv("real_summary.csv", summarize(cases, accuracy, references, timings))
    metadata = {
        "pricing_seeds": list(ERROR_SEEDS), "timing_seeds": list(TIMING_SEEDS),
        "minimum_timing_seconds": MIN_TIMING_SECONDS, "timing_repeats": REPEATS,
        "threads_per_process": 1, "available_benchmark_cpus": cpus,
        "python": sys.version.split()[0], "numpy": np.__version__,
        "pilot_paths": PILOT, "block_size": BLOCK, "reference_seeds": [91001, 91002, 91003],
        "black_76_single_observation_check": check,
        "total_wall_seconds": perf_counter() - started,
    }
    (RAW / "real_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Real-data experiments complete in {metadata['total_wall_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
