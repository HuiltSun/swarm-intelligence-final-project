"""
实验一 任务1：无约束一阶梯度与拟牛顿优化方法对比
最速下降法 (Steepest Descent) vs BFGS 拟牛顿法
测试函数：Rosenbrock 香蕉函数
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

# 中文字体设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 测试函数定义 ============================
def rosenbrock(x):
    """Rosenbrock 香蕉函数 f(x,y) = 100(y-x^2)^2 + (1-x)^2，全局最优 f(1,1)=0"""
    return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def rosenbrock_grad(x):
    """Rosenbrock 函数梯度解析式"""
    dfdx = -400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0])
    dfdy = 200.0 * (x[1] - x[0] ** 2)
    return np.array([dfdx, dfdy])


def sphere(x):
    return float(np.sum(x ** 2))


def sphere_grad(x):
    return 2.0 * x


# ============================ 线搜索（Armijo 回溯） ============================
def armijo_line_search(f, grad, x, d, alpha0=1.0, rho=0.5, c=1e-4, max_iter=50):
    """Armijo 非精确线搜索：返回步长 alpha 与函数评价次数"""
    alpha = alpha0
    fx = f(x)
    gd = float(np.dot(grad, d))
    n_fe = 0
    for _ in range(max_iter):
        x_new = x + alpha * d
        n_fe += 1
        if f(x_new) <= fx + c * alpha * gd:
            return alpha, n_fe
        alpha *= rho
    return alpha, n_fe


# ============================ 最速下降法 ============================
def steepest_descent(f, grad, x0, max_iter=20000, tol=1e-6):
    """最速下降法：d_k = -g_k"""
    x = np.array(x0, dtype=float)
    n_fe = 0            # 函数评价次数
    history = [x.copy()]
    f_hist = [f(x)]
    n_fe += 1
    t0 = time.perf_counter()

    for k in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            break
        d = -g                                   # 负梯度方向
        alpha, fe = armijo_line_search(f, g, x, d)
        n_fe += fe
        x = x + alpha * d
        n_fe += 1
        history.append(x.copy())
        f_hist.append(f(x))

    elapsed = time.perf_counter() - t0
    return {
        "x": x, "f": f(x), "iters": k + 1, "fes": n_fe,
        "time": elapsed, "path": np.array(history), "f_hist": np.array(f_hist),
    }


# ============================ BFGS 拟牛顿法 ============================
def bfgs(f, grad, x0, max_iter=2000, tol=1e-6):
    """BFGS 拟牛顿法：用割线方程迭代更新 Hessian 逆矩阵近似 H_k"""
    n = len(x0)
    x = np.array(x0, dtype=float)
    H = np.eye(n)                 # 初始 Hessian 逆近似取单位阵
    n_fe = 1
    f_hist = [f(x)]
    history = [x.copy()]
    t0 = time.perf_counter()

    for k in range(max_iter):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            break
        d = -H @ g                                # 拟牛顿方向
        alpha, fe = armijo_line_search(f, g, x, d, alpha0=1.0)
        n_fe += fe

        x_new = x + alpha * d
        g_new = grad(x_new)
        s = x_new - x                             # 位移向量
        y = g_new - g                             # 梯度差向量

        # BFGS 更新公式
        sy = float(s @ y)
        if sy > 1e-12:                            # 保证曲率条件，避免除零
            rho = 1.0 / sy
            I = np.eye(n)
            V = I - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)

        x = x_new
        n_fe += 1
        history.append(x.copy())
        f_hist.append(f(x))

    elapsed = time.perf_counter() - t0
    return {
        "x": x, "f": f(x), "iters": k + 1, "fes": n_fe,
        "time": elapsed, "path": np.array(history), "f_hist": np.array(f_hist),
    }


# ============================ 实验主流程 ============================
def run_experiment():
    x_star = np.array([1.0, 1.0])          # Rosenbrock 理论最优解
    starts = [
        np.array([-1.2, 1.0]),             # 经典困难初始点
        np.array([0.0, 0.0]),
        np.array([2.0, 2.0]),
    ]

    print("=" * 78)
    print("实验一 任务1：最速下降法 vs BFGS 拟牛顿法（Rosenbrock 函数）")
    print("=" * 78)

    results = {}
    for x0 in starts:
        print(f"\n【初始点 x0 = {x0}】")
        print("-" * 78)
        print(f"{'算法':<12}{'最优解 x*':<28}{'f(x*)':<16}{'迭代次数':<10}"
              f"{'FEs':<10}{'时间(s)':<10}{'||x-x*||':<10}")
        row = {}
        for name, algo in [("最速下降法", steepest_descent), ("BFGS", bfgs)]:
            r = algo(rosenbrock, rosenbrock_grad, x0)
            dist = float(np.linalg.norm(r["x"] - x_star))
            print(f"{name:<12}{str(np.round(r['x'], 6)):<28}{r['f']:<16.6e}"
                  f"{r['iters']:<10}{r['fes']:<10}{r['time']:<10.4f}{dist:<10.6e}")
            row[name] = r
        results[tuple(x0)] = row

    # ---------- 绘制寻优轨迹等高线图 ----------
    x0 = starts[0]
    row = results[tuple(x0)]
    xs = np.linspace(-2.0, 2.0, 400)
    ys = np.linspace(-1.0, 3.0, 400)
    X, Y = np.meshgrid(xs, ys)
    Z = 100.0 * (Y - X ** 2) ** 2 + (1.0 - X) ** 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (name, r) in zip(axes, row.items()):
        cs = ax.contour(X, Y, np.log1p(Z), levels=40, cmap="viridis", linewidths=0.8)
        p = r["path"]
        ax.plot(p[:, 0], p[:, 1], "r.-", markersize=4, linewidth=1.2, label="寻优轨迹")
        ax.plot(p[0, 0], p[0, 1], "bo", markersize=9, label="初始点")
        ax.plot(1.0, 1.0, "k*", markersize=14, label="理论最优(1,1)")
        ax.set_title(f"{name}（迭代 {r['iters']} 次）")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.legend(loc="upper right", fontsize=9)
        fig.colorbar(cs, ax=ax, label="log(1+f)")
    plt.suptitle(f"Rosenbrock 函数寻优轨迹对比（初始点 {x0}）", fontsize=14)
    plt.tight_layout()
    plt.savefig("exp1_task1_trajectory.png", dpi=150)
    print("\n[已保存] exp1_task1_trajectory.png")

    # ---------- 绘制收敛曲线 ----------
    plt.figure(figsize=(10, 6))
    for name, r in row.items():
        plt.semilogy(np.arange(len(r["f_hist"])), r["f_hist"] + 1e-16,
                     linewidth=1.8, label=f"{name}（{r['iters']} 次迭代）")
    plt.xlabel("迭代次数"); plt.ylabel("目标函数值 f(x)（对数坐标）")
    plt.title(f"收敛曲线对比（初始点 {x0}）")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("exp1_task1_convergence.png", dpi=150)
    print("[已保存] exp1_task1_convergence.png")

    return results


if __name__ == "__main__":
    run_experiment()
