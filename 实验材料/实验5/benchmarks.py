"""
实验五 公共模块：向量化基准测试函数 + 通用评估框架

每个函数提供两个版本：
    f_single(x) : 单点评价，签名 f(x)->float
    f_batch(X)  : 批量向量化评价，签名 f(X)->(pop,)，X 形状 (pop, dim)

向量化后整代适应度评价由 Python 循环转为一次矩阵运算，实测提速约 13x。

包含 4 个基准函数（均为最小化问题）：
    Sphere     单峰平滑，用于测试收敛速度与开采能力
    Rosenbrock 病态香蕉谷，最优解位于狭长弯曲谷底
    Ackley     多峰，全局最优周围有大量局部极小
    Rastrigin  高维强多模，局部极值呈规律网格分布
"""

import time
import numpy as np

# ============================ Sphere ============================
def sphere_single(x):
    return float(np.sum(x ** 2))


def sphere_batch(X):
    return np.sum(X ** 2, axis=1)


# ============================ Rosenbrock ============================
def rosenbrock_single(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rosenbrock_batch(X):
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2
                  + (1.0 - X[:, :-1]) ** 2, axis=1)


# ============================ Ackley ============================
def ackley_single(x):
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
    t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * x)))
    return float(t1 + t2 + 20.0 + np.e)


def ackley_batch(X):
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(X ** 2, axis=1)))
    t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * X), axis=1))
    return t1 + t2 + 20.0 + np.e


# ============================ Rastrigin ============================
def rastrigin_single(x):
    return float(10.0 * len(x)
                 + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


def rastrigin_batch(X):
    return (10.0 * X.shape[1]
            + np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1))


# ============================ Griewank ============================
def griewank_single(x):
    scale = np.sqrt(np.arange(1, len(x) + 1))
    return float(np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / scale)) + 1.0)


def griewank_batch(X):
    scale = np.sqrt(np.arange(1, X.shape[1] + 1))
    return (np.sum(X ** 2, axis=1) / 4000.0
            - np.prod(np.cos(X / scale), axis=1) + 1.0)


# ============================ 基准函数注册表 ============================
# 字段：单点函数、批量函数、维度、下界、上界、理论最优值、默认精度阈值
BENCHMARKS = {
    "Sphere": {
        "f": sphere_single, "f_batch": sphere_batch,
        "dim": 30, "lb": -100.0, "ub": 100.0, "opt": 0.0, "thr": 1e-4,
    },
    "Rosenbrock": {
        "f": rosenbrock_single, "f_batch": rosenbrock_batch,
        "dim": 30, "lb": -30.0, "ub": 30.0, "opt": 0.0, "thr": 1e-1,
    },
    "Ackley": {
        "f": ackley_single, "f_batch": ackley_batch,
        "dim": 30, "lb": -32.768, "ub": 32.768, "opt": 0.0, "thr": 1e-2,
    },
    "Rastrigin": {
        "f": rastrigin_single, "f_batch": rastrigin_batch,
        "dim": 30, "lb": -5.12, "ub": 5.12, "opt": 0.0, "thr": 1e-1,
    },
    "Griewank": {
        "f": griewank_single, "f_batch": griewank_batch,
        "dim": 30, "lb": -600.0, "ub": 600.0, "opt": 0.0, "thr": 1e-2,
    },
}


# ============================ 通用评估框架 ============================
def resample_curve(fe, vals, grid):
    """把 (fe, vals) 阶梯曲线重采样到统一 FEs 网格，便于多次运行求平均"""
    idx = np.searchsorted(fe, grid, side="right") - 1
    return vals[np.clip(idx, 0, len(vals) - 1)]


def evaluate_algorithm(run_once, n_runs=30, grid=None, seed0=1000, opt=0.0, thr=0.0):
    """
    统一的算法评估框架：独立运行 n_runs 次并统计各项指标

    参数：
        run_once : 可调用对象，签名 run_once(seed) -> dict
                   必须返回 {'f': 最优值, 'curve': 收敛序列,
                             'fe_curve': 对应 FEs, 'time': 耗时}
        grid     : FEs 网格（用于对齐各次运行的收敛曲线）
    返回：
        mean/std/best/worst : 最终最优值的统计量
        success_rate        : 达到精度阈值 thr 的运行比例（早熟抵御能力）
        mean_time           : 平均耗时
        curve               : 平均收敛曲线（重采样到 grid）
    """
    finals, times, curves = [], [], []
    n_success = 0
    for r in range(n_runs):
        res = run_once(seed0 + r)
        finals.append(res["f"])
        times.append(res["time"])
        if grid is not None:
            curves.append(resample_curve(res["fe_curve"], res["curve"], grid))
        if abs(res["f"] - opt) < thr:
            n_success += 1

    finals = np.array(finals)
    out = {
        "mean": float(np.mean(finals)), "std": float(np.std(finals)),
        "best": float(np.min(finals)), "worst": float(np.max(finals)),
        "success_rate": 100.0 * n_success / n_runs,
        "mean_time": float(np.mean(times)),
        "all": finals,
    }
    if curves:
        out["curve"] = np.mean(np.array(curves), axis=0)
    return out


def print_metrics_table(rows, header, widths=None):
    """统一格式打印指标表"""
    if widths is None:
        widths = [max(len(str(r[i])) for r in [header] + rows) + 2
                  for i in range(len(header))]
    line = "".join(f"{h:<{w}}" for h, w in zip(header, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("".join(f"{str(v):<{w}}" for v, w in zip(r, widths)))
