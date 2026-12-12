"""固定一百万条路径，对比单核串行分块和六进程分块。"""
from __future__ import annotations

import csv
import json
import math
import os
from statistics import median
from time import perf_counter

from src.runtime import ROOT, SINGLE_THREAD_ENV

os.environ.update(SINGLE_THREAD_ENV)

import numpy as np

from src.parallel import aggregate_blocks, block_jobs, block_statistics, dispatch_on

PATHS = 1_000_000
WORKERS = 6
REPEATS = 3


def _measure(dispatch, jobs, workers, cpus, seed, block_size):
    aggregate_blocks(dispatch(block_statistics, jobs))  # 预热在计时之外。
    rows = []
    for repeat in range(1, REPEATS + 1):
        start = perf_counter()
        count, price, se = aggregate_blocks(dispatch(block_statistics, jobs))
        elapsed = perf_counter() - start
        rows.append({
            "workers": workers, "repeat": repeat, "n": count, "seed": seed,
            "block_size": block_size, "blocks": len(jobs), "estimate": price,
            "standard_error": se, "wall_seconds": elapsed,
            "cpu_affinity": " ".join(map(str, cpus)),
        })
    return rows


def main():
    config = json.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    model = config["model"]
    block_size = config["experiment"]["block_size"]
    seed = config["experiment"]["seeds"][0]
    jobs = block_jobs(model, PATHS, block_size, np.random.SeedSequence(seed))
    cpus = sorted(os.sched_getaffinity(0))[:WORKERS]
    if len(cpus) < WORKERS:
        raise RuntimeError(f"The benchmark needs {WORKERS} available CPU cores.")
    with dispatch_on(cpus[:1]) as (dispatch, _):
        serial = _measure(dispatch, jobs, 1, cpus[:1], seed, block_size)
    with dispatch_on(cpus) as (dispatch, _):
        parallel = _measure(dispatch, jobs, WORKERS, cpus, seed, block_size)

    rows = serial + parallel
    for row in rows:
        if row["n"] != PATHS or any(
            not math.isclose(row[key], serial[0][key], rel_tol=0, abs_tol=1e-12)
            for key in ("estimate", "standard_error")
        ):
            raise RuntimeError("Serial and parallel estimates differ on the same paths.")

    result = ROOT / "results/raw/parallel_runs.csv"
    result.parent.mkdir(parents=True, exist_ok=True)
    with result.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    serial_time = median(row["wall_seconds"] for row in serial)
    parallel_time = median(row["wall_seconds"] for row in parallel)
    print(f"{PATHS:,} matched paths across {len(jobs)} blocks")
    print(f"Serial: {serial_time*1000:.2f} ms; parallel: {parallel_time*1000:.2f} ms; "
          f"speedup: {serial_time/parallel_time:.2f}x")
    print(f"Price: {serial[0]['estimate']:.12f}; SE: {serial[0]['standard_error']:.12f}")
    print(result.relative_to(ROOT))


if __name__ == "__main__":
    main()
