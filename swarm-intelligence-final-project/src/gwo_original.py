"""GWO 原论文（Mirjalili et al., 2014）连续域复现：算法内核与基准函数。

论文：S. Mirjalili, S.M. Mirjalili, A. Lewis,
      "The Grey Wolf Optimizer", Advances in Engineering Software 69 (2014) 46-61.

本文件只实现论文第 3 节的连续域 GWO（不涉及二进制 BGWO）：
    D = |C · Xp(t) - X(t)|
    X1 = Xα - A1 · Dα,  X2 = Xβ - A2 · Dβ,  X3 = Xδ - A3 · Dδ
    X(t+1) = (X1 + X2 + X3) / 3
    A = 2a·r1 - a,  C = 2·r2,  a = 2(1 - t/T)
"""
import numpy as np

# ---------------- 超参数（论文第 4 节实验设置） ----------------
POP = 30      # 种群规模 N
ITERS = 500   # 最大迭代次数 T


# ---------------- 基准函数（全部按行向量批量计算） ----------------
def sphere(X):
    """F1 Sphere，[−100,100]^d，f*=0。"""
    return np.sum(X * X, axis=-1)


def schwefel_222(X):
    """F2 Schwefel 2.22（绝对值之和 + 乘积），[−10,10]^d，f*=0。"""
    A = np.abs(X)
    return np.sum(A, axis=-1) + np.prod(A, axis=-1)


def rosenbrock(X):
    """F5 Rosenbrock，[−30,30]^d，f*=0（x=(1,...,1)）。"""
    return np.sum(100.0 * (X[..., 1:] - X[..., :-1] ** 2) ** 2
                  + (X[..., :-1] - 1.0) ** 2, axis=-1)


def rastrigin(X):
    """F8 Rastrigin，[−5.12,5.12]^d，f*=0。"""
    return np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X) + 10.0, axis=-1)


def ackley(X):
    """F9 Ackley，[−32,32]^d，f*=0。"""
    d = X.shape[-1]
    return (-20.0 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=-1) / d))
            - np.exp(np.sum(np.cos(2.0 * np.pi * X), axis=-1) / d)
            + 20.0 + np.e)


def griewank(X):
    """F10 Griewank，[−600,600]^d，f*=0（可选附加函数）。"""
    d = X.shape[-1]
    i = np.arange(1, d + 1, dtype=float)
    return (np.sum(X ** 2, axis=-1) / 4000.0
            - np.prod(np.cos(X / np.sqrt(i)), axis=-1) + 1.0)


# key / 名称 / 公式 / 搜索区间 / 理论最优
BENCHMARKS = [
    {"key": "F1", "name": "Sphere", "cn": "球函数",
     "formula": "f(x)=Σ_{i=1}^{d} x_i^2", "lb": -100.0, "ub": 100.0,
     "fstar": 0.0, "fn": sphere},
    {"key": "F2", "name": "Schwefel 2.22", "cn": "Schwefel 2.22",
     "formula": "f(x)=Σ|x_i|+Π|x_i|", "lb": -10.0, "ub": 10.0,
     "fstar": 0.0, "fn": schwefel_222},
    {"key": "F5", "name": "Rosenbrock", "cn": "Rosenbrock",
     "formula": "f(x)=Σ[100(x_{i+1}-x_i^2)^2+(x_i-1)^2]", "lb": -30.0, "ub": 30.0,
     "fstar": 0.0, "fn": rosenbrock},
    {"key": "F8", "name": "Rastrigin", "cn": "Rastrigin",
     "formula": "f(x)=Σ[x_i^2-10cos(2πx_i)+10]", "lb": -5.12, "ub": 5.12,
     "fstar": 0.0, "fn": rastrigin},
    {"key": "F9", "name": "Ackley", "cn": "Ackley",
     "formula": "f(x)=-20exp(-0.2√(Σx_i^2/d))-exp(Σcos(2πx_i)/d)+20+e",
     "lb": -32.0, "ub": 32.0, "fstar": 0.0, "fn": ackley},
    {"key": "F10", "name": "Griewank", "cn": "Griewank",
     "formula": "f(x)=Σx_i^2/4000-Πcos(x_i/√i)+1", "lb": -600.0, "ub": 600.0,
     "fstar": 0.0, "fn": griewank},
]


# ---------------- GWO 主体 ----------------
def gwo(fn, dim, lb, ub, pop=POP, iters=ITERS, seed=0):
    """单次 GWO 运行。

    参数
    ----
    fn : callable，接受 (pop, dim) 数组、返回 (pop,) 适应度
    dim : 维度；lb/ub : 搜索区间（标量）
    pop : 种群规模；iters : 最大迭代次数；seed : 随机种子

    返回
    ----
    dict(best, best_x, history, mean_history, a_traj)
        history     : 长度 iters+1，每代结束时的全局最优（含初始化）
        mean_history: 长度 iters+1，每代种群平均适应度
        a_traj      : 长度 iters+1，控制参数 a 的轨迹
    """
    rng = np.random.default_rng(seed)
    X = rng.uniform(lb, ub, size=(pop, dim))
    fit = fn(X)

    order = np.argsort(fit, kind="stable")
    Xa, Xb, Xd = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
    fa, fb, fd = float(fit[order[0]]), float(fit[order[1]]), float(fit[order[2]])

    best, best_x = fa, Xa.copy()
    history = np.empty(iters + 1)
    mean_history = np.empty(iters + 1)
    a_traj = np.empty(iters + 1)
    history[0] = best
    mean_history[0] = float(fit.mean())
    a_traj[0] = 2.0

    for t in range(iters):
        a = 2.0 * (1.0 - t / float(iters))      # a 由 2 线性降到 0
        a_traj[t + 1] = a

        # 三头狼引导：D = |C·Xp − X|, X_k = Xp − A·D
        A1 = 2.0 * a * rng.random((pop, dim)) - a
        C1 = 2.0 * rng.random((pop, dim))
        X1 = Xa - A1 * np.abs(C1 * Xa - X)

        A2 = 2.0 * a * rng.random((pop, dim)) - a
        C2 = 2.0 * rng.random((pop, dim))
        X2 = Xb - A2 * np.abs(C2 * Xb - X)

        A3 = 2.0 * a * rng.random((pop, dim)) - a
        C3 = 2.0 * rng.random((pop, dim))
        X3 = Xd - A3 * np.abs(C3 * Xd - X)

        X = (X1 + X2 + X3) / 3.0
        fit = fn(X)

        # 更新 α / β / δ（按适应度升序级联替换）
        for i in np.argsort(fit, kind="stable"):
            f = float(fit[i])
            if f < fa:
                fd, Xd = fb, Xb.copy()
                fb, Xb = fa, Xa.copy()
                fa, Xa = f, X[i].copy()
            elif f < fb:
                fd, Xd = fb, Xb.copy()
                fb, Xb = f, X[i].copy()
            elif f < fd:
                fd, Xd = f, X[i].copy()

        if fa < best:
            best, best_x = fa, Xa.copy()

        history[t + 1] = best
        mean_history[t + 1] = float(fit.mean())

    return {"best": float(best), "best_x": best_x, "history": history,
            "mean_history": mean_history, "a_traj": a_traj}
