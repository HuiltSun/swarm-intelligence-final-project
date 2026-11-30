"""
实验一 任务2：基于无导数信息的直接搜索法 —— Nelder-Mead 单纯形算法
针对不可微 / 导数难以计算的目标函数，在二维空间中观察单纯形的
反射、扩展、收缩、压缩等几何形变过程。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 测试函数 ============================
def rosenbrock(x):
    return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def ackley(x):
    """Ackley 多峰函数，全局最优 f(0,0)=0（存在大量局部极小）"""
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    s1 = -a * np.exp(-b * np.sqrt(0.5 * (x[0] ** 2 + x[1] ** 2)))
    s2 = -np.exp(0.5 * (np.cos(c * x[0]) + np.cos(c * x[1])))
    return float(s1 + s2 + a + np.e)


def beale(x):
    """Beale 病态函数，全局最优 f(3,0.5)=0"""
    return float((1.5 - x[0] + x[0] * x[1]) ** 2 +
                 (2.25 - x[0] + x[0] * x[1] ** 2) ** 2 +
                 (2.625 - x[0] + x[0] * x[1] ** 3) ** 2)


# ============================ Nelder-Mead 单纯形算法 ============================
def nelder_mead(f, x0, step=0.5, max_iter=2000, tol=1e-8,
                alpha=1.0, gamma=2.0, rho=0.5, sigma=0.5):
    """
    Nelder-Mead 单纯形算法
    参数：
        alpha : 反射系数（默认 1.0）
        gamma : 扩展系数（默认 2.0）
        rho   : 收缩系数（默认 0.5）
        sigma : 压缩（缩边）系数（默认 0.5）
    """
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)

    # ---- 1) 初始化单纯形：n+1 个顶点 ----
    simplex = [x0.copy()]
    for i in range(n):
        p = x0.copy()
        p[i] += step
        simplex.append(p)
    simplex = np.array(simplex)

    n_fe = 0
    history = []                      # 记录每轮单纯形位置（用于绘图）
    n_reflect = n_expand = n_contract = n_shrink = 0

    t0 = time.perf_counter()
    for it in range(max_iter):
        # ---- 2) 排序：f(x_1) <= ... <= f(x_{n+1}) ----
        order = np.argsort([f(p) for p in simplex])
        n_fe += len(simplex)
        simplex = simplex[order]
        fvals = np.array([f(p) for p in simplex])
        n_fe += len(simplex)

        history.append(simplex.copy())

        # ---- 3) 收敛判据：单纯形尺寸与函数值离散度 ----
        size = np.max(np.linalg.norm(simplex[1:] - simplex[0], axis=1))
        fspread = np.max(np.abs(fvals - fvals[0]))
        if size < tol and fspread < tol:
            break

        # ---- 4) 计算除最坏点外的形心 ----
        centroid = np.mean(simplex[:-1], axis=0)
        x_worst = simplex[-1]
        f_worst = fvals[-1]
        f_best = fvals[0]
        f_second_worst = fvals[-2]

        # ---- 5) 反射 ----
        x_r = centroid + alpha * (centroid - x_worst)
        f_r = f(x_r); n_fe += 1
        if f_best <= f_r < f_second_worst:
            simplex[-1] = x_r                     # 接受反射点
            n_reflect += 1
            continue

        # ---- 6) 扩展（反射点优于最优点） ----
        if f_r < f_best:
            x_e = centroid + gamma * (x_r - centroid)
            f_e = f(x_e); n_fe += 1
            if f_e < f_r:
                simplex[-1] = x_e; n_expand += 1   # 接受扩展点
            else:
                simplex[-1] = x_r; n_reflect += 1  # 接受反射点
            continue

        # ---- 7) 收缩（反射点比次差点更差） ----
        if f_r < f_worst:
            # 外收缩
            x_c = centroid + rho * (x_r - centroid)
            f_c = f(x_c); n_fe += 1
            if f_c <= f_r:
                simplex[-1] = x_c; n_contract += 1
                continue
        else:
            # 内收缩
            x_c = centroid - rho * (centroid - x_worst)
            f_c = f(x_c); n_fe += 1
            if f_c < f_worst:
                simplex[-1] = x_c; n_contract += 1
                continue

        # ---- 8) 压缩（缩边）：所有点向最优点靠拢 ----
        for i in range(1, n + 1):
            simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])
        n_shrink += 1

    elapsed = time.perf_counter() - t0
    best = simplex[0]
    return {
        "x": best, "f": f(best), "iters": it + 1, "fes": n_fe,
        "time": elapsed, "history": history,
        "stats": {"反射": n_reflect, "扩展": n_expand,
                  "收缩": n_contract, "压缩": n_shrink},
    }


# ============================ 实验主流程 ============================
def run_experiment():
    print("=" * 78)
    print("实验一 任务2：Nelder-Mead 单纯形算法（无导数直接搜索法）")
    print("=" * 78)

    cases = [
        ("Rosenbrock", rosenbrock, np.array([-1.2, 1.0]), np.array([1.0, 1.0]), 0.0),
        ("Ackley",     ackley,     np.array([1.5, 1.5]),   np.array([0.0, 0.0]), 0.0),
        ("Beale",      beale,      np.array([1.0, 1.0]),   np.array([3.0, 0.5]), 0.0),
    ]

    print(f"\n{'函数':<12}{'初始点':<16}{'最优解':<26}{'f(x*)':<14}"
          f"{'迭代':<8}{'FEs':<8}{'时间(s)':<10}{'误差':<12}")
    print("-" * 110)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (name, f, x0, x_star, f_star) in zip(axes, cases):
        r = nelder_mead(f, x0)
        err = abs(r["f"] - f_star)
        print(f"{name:<12}{str(x0):<16}{str(np.round(r['x'], 6)):<26}"
              f"{r['f']:<14.6e}{r['iters']:<8}{r['fes']:<8}"
              f"{r['time']:<10.4f}{err:<12.3e}")

        print(f"    单纯形操作统计：{r['stats']}")

        # ---------- 绘制单纯形形变过程 ----------
        pad = 1.6
        lo = np.min(np.vstack([h for h in r["history"][:60]]) - pad, axis=0)
        hi = np.max(np.vstack([h for h in r["history"][:60]]) + pad, axis=0)
        xs = np.linspace(lo[0], hi[0], 300)
        ys = np.linspace(lo[1], hi[1], 300)
        X, Y = np.meshgrid(xs, ys)
        Z = np.array([[f(np.array([a, b])) for a in xs] for b in ys])

        cs = ax.contour(X, Y, np.log1p(Z), levels=30, cmap="viridis", linewidths=0.7)
        n_show = min(12, len(r["history"]))
        idxs = np.linspace(0, n_show - 1, n_show).astype(int)
        cmap = plt.cm.autumn
        for j, i in enumerate(idxs):
            tri = np.vstack([r["history"][i], r["history"][i][0]])
            ax.plot(tri[:, 0], tri[:, 1], "-", color=cmap(j / max(n_show - 1, 1)),
                    linewidth=1.4, alpha=0.9)
        ax.plot(x0[0], x0[1], "bo", markersize=9, label="初始点")
        ax.plot(r["x"][0], r["x"][1], "r*", markersize=15, label="收敛点")
        ax.plot(x_star[0], x_star[1], "k+", markersize=12, mew=2.5, label="理论最优")
        ax.set_title(f"{name}：单纯形演化（前 {n_show} 次迭代）")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.legend(fontsize=8, loc="best")
        fig.colorbar(cs, ax=ax, label="log(1+f)")

    plt.suptitle("Nelder-Mead 单纯形几何形变过程（颜色由浅到深表示迭代推进）", fontsize=14)
    plt.tight_layout()
    plt.savefig("exp1_task2_simplex.png", dpi=150)
    print("\n[已保存] exp1_task2_simplex.png")

    # ---------- 收敛曲线 ----------
    plt.figure(figsize=(10, 6))
    for name, f, x0, x_star, f_star in cases:
        r = nelder_mead(f, x0)
        fseq = []
        for s in r["history"]:
            fseq.append(f(s[0]))
        plt.semilogy(np.arange(len(fseq)), np.array(fseq) + 1e-16,
                     linewidth=1.8, label=f"{name}（{r['iters']} 次迭代）")
    plt.xlabel("迭代次数"); plt.ylabel("最优顶点函数值（对数坐标）")
    plt.title("Nelder-Mead 在不同函数上的收敛曲线")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("exp1_task2_convergence.png", dpi=150)
    print("[已保存] exp1_task2_convergence.png")


if __name__ == "__main__":
    run_experiment()
