"""离散算术亚式看涨期权的一维递推积分。"""
from math import exp, log, sqrt

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr, roots_hermitenorm


def integration_price(model, grid_points, nodes, width=7.0):
    """在剩余支付缺口的网格上，由一个观察日递推到完整观察期。

    令 R 是一期价格比，U_j(x) 是 j 期价格比累乘和超过 x 的
    未折现期望。独立增量给出 U_j(x)=E[R U_{j-1}(x/R-1)]。
    """
    m, maturity = model["steps"], model["maturity"]
    s0, strike = model["s0"], model["strike"]
    rate, sigma = model["rate"], model["sigma"]
    drift = model.get("drift", rate)
    dt = maturity / m
    discount = exp(-rate * maturity)
    strike_ratio = m * strike / s0
    expected_ratios = np.exp(drift * dt * np.arange(1, m + 1))
    expected_sum = np.cumsum(expected_ratios)
    if sigma == 0 or maturity == 0 or strike <= 0:
        return discount * max(s0 * float(expected_sum[-1]) / m - strike, 0.0)

    sigma_dt = sigma * sqrt(dt)
    mu = (drift - 0.5 * sigma**2) * dt

    # 一个观察日时，所需条件期望可直接用截断对数正态的一阶矩计算。
    def one_step(x):
        d2 = (mu - np.log(x)) / sigma_dt
        return expected_ratios[0] * ndtr(d2 + sigma_dt) - x * ndtr(d2)

    if m == 1:
        return float(discount * s0 * one_step(strike_ratio))

    upper = max(float(expected_sum[-1]), strike_ratio) * exp(
        width * sigma * sqrt(maturity) + abs(drift) * maturity
    )
    grid = np.linspace(0, upper, grid_points + 1)
    normals, weights = roots_hermitenorm(nodes)
    ratios = np.exp(mu + sigma_dt * normals)
    weights = weights * ratios / sqrt(2 * np.pi)
    query = grid[:, None] / ratios - 1
    negative = query <= 0
    beyond = query > upper
    inside = np.clip(query, 0, upper)

    values = np.empty_like(grid)
    values[0] = expected_sum[0]
    values[1:] = one_step(grid[1:])
    for periods in range(2, m + 1):
        curve = CubicSpline(grid, values, extrapolate=False)
        contribution = curve(inside)
        # 缺口为非正时赔付已确定为线性函数。右端以零截断并单独扩大网格检验。
        contribution[negative] = expected_sum[periods - 2] - query[negative]
        contribution[beyond] = 0.0
        values = contribution @ weights
        values[0] = expected_sum[periods - 1]
    return float(discount * (s0 / m) * CubicSpline(grid, values)(strike_ratio))
