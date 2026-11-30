"""
实验四/五 公共模块：向量化基准测试函数

每个函数提供两个版本：
    f_single(x) : 单点评价，签名 f(x)->float
    f_batch(X)  : 批量向量化评价，签名 f(X)->(pop,)，X 形状 (pop, dim)

向量化后整代适应度评价由 Python 循环转为一次矩阵运算，实测提速约 13x。

包含 5 个经典基准函数（均为最小化问题）：
    Sphere     单峰平滑，用于测试收敛速度与开采能力
    Rosenbrock 病态香蕉谷，最优解位于狭长弯曲谷底
    Ackley     多峰，全局最优周围有大量局部极小
    Rastrigin  高维强多模，局部极值呈规律网格分布
    Griewank   多峰，局部极值随维度增加而急剧增多
"""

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
