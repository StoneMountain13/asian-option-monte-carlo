"""模拟基准和沪铜案例共用的路径分块、统计量合并与进程调度。"""
from contextlib import contextmanager
import math
import multiprocessing as mp
import os
from time import perf_counter

import numpy as np

from .pricing import _payoffs


def block_jobs(model, n, block_size, stream, beta=None, control_mean=0.0):
    """每个块固定使用一条派生随机流，核数和调度顺序不改变抽样。"""
    counts = [min(block_size, n - start) for start in range(0, n, block_size)]
    seeds = stream.spawn(len(counts))
    return [(count, model, seed, beta, control_mean) for count, seed in zip(counts, seeds)]


def block_statistics(job):
    """单块只返回样本数、均值和离差平方和。"""
    count, model, block_seed, beta, control_mean = job
    payoff, control = _payoffs(np.random.default_rng(block_seed), count, model, beta is not None)
    if beta is not None:
        payoff -= beta * (control - control_mean)
    mean = float(payoff.mean())
    centered = payoff - mean
    return count, mean, float(centered @ centered)


def aggregate_blocks(blocks):
    """合并块内与块间离差，计算整体均值和估价标准误。"""
    blocks = list(blocks)
    total = sum(count for count, _, _ in blocks)
    mean = math.fsum(count * block_mean for count, block_mean, _ in blocks) / total
    m2 = math.fsum(
        block_m2 + count * (block_mean - mean) ** 2
        for count, block_mean, block_m2 in blocks
    )
    return total, mean, math.sqrt(m2 / (total * (total - 1)))


@contextmanager
def dispatch_on(cpus):
    """单核按顺序计算，多核按任务顺序收集结果，退出时恢复 CPU 亲和性。"""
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
