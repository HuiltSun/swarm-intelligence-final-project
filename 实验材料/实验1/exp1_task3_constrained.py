"""
实验一 任务3：连续约束优化问题求解
外点惩罚函数法 (Exterior Penalty Function, EPF)
vs 增广拉格朗日乘子法 (Augmented Lagrangian Method, ALM)

测试问题（自设计，含等式与不等式约束，且有解析 KKT 解）：
    min  f(x) = (x1 - 2)^2 + x2^2
    s.t. h(x)  = x1 + x2 - 2 = 0        (等式约束)
         g1(x) = 1 - x1 >= 0            (不等式约束，起作用/active)
         g2(x) = x2 - 0.2 >= 0          (不等式约束，不起作用/inactive)

解析最优解（KKT 条件）：
    x* = (1, 1),  f* = 2
    乘子：lambda* = -2,  mu1* = 4,  mu2* = 0
推导：无约束极小点 (2,0) 不满足 g1，故 g1 起作用 x1=1；
      由 h 得 x2=1；验证 g2 松弛（1-0.2=0.8 > 0）；
      由平稳性 ∇f + lambda*∇h - mu*∇g = 0：
        ∇f = (-2, 2), ∇h = (1, 1), ∇g1 = (-1, 0)
        → 2 + lambda = 0  =>  lambda* = -2
        → -2 + lambda + mu1 = 0  =>  mu1* = 4 >= 0（起作用约束乘子非负）
      互补松弛：mu2* * g2 = 0  =>  mu2* = 0
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 问题定义 ============================
def f(x):
    return (x[0] - 2.0) ** 2 + x[1] ** 2


def h(x):
    """等式约束 h(x) = 0"""
    return np.array([x[0] + x[1] - 2.0])


def g(x):
    """不等式约束 g(x) >= 0"""
    return np.array([
        1.0 - x[0],
        x[1] - 0.2,
    ])


def max_violation(x):
    """最大约束违反量：max( max|h| , max(0, -g) )"""
    hv = float(np.max(np.abs(h(x))))
    gv = float(np.max(np.maximum(0.0, -g(x))))
    return max(hv, gv)


def numerical_grad(fun, x, eps=1e-7):
    """数值梯度（中心差分），用于无解析梯度的场景"""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        grad[i] = (fun(xp) - fun(xm)) / (2 * eps)
    return grad


# ============================ 无约束子问题求解器（BFGS + Armijo） ============================
def bfgs_minimize(fun, x0, tol=1e-9, max_iter=500):
    """用 BFGS 求解无约束子问题，返回最优解与函数评价次数"""
    n = len(x0)
    x = np.array(x0, dtype=float)
    H = np.eye(n)
    n_fe = 0
    for _ in range(max_iter):
        gk = numerical_grad(fun, x)
        n_fe += 2 * n
        if np.linalg.norm(gk) < tol:
            break
        d = -H @ gk
        # Armijo 线搜索
        alpha, c = 1.0, 1e-4
        fx = fun(x); n_fe += 1
        while alpha > 1e-12:
            if fun(x + alpha * d) <= fx + c * alpha * float(gk @ d):
                break
            alpha *= 0.5
            n_fe += 1
        x_new = x + alpha * d
        g_new = numerical_grad(fun, x_new)
        n_fe += 2 * n
        s = x_new - x
        y = g_new - gk
        sy = float(s @ y)
        if sy > 1e-12:
            rho = 1.0 / sy
            V = np.eye(n) - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)
        x = x_new
    return x, n_fe


# ============================ 外点惩罚函数法 ============================
def exterior_penalty(x0, sigma0=1.0, c=10.0, max_outer=12, tol=1e-7):
    """
    外点惩罚函数法
    增广目标：P(x, sigma) = f(x) + sigma*[ sum h_i^2 + sum (min(0,g_j))^2 ]
    sigma 逐步放大（sigma <- c*sigma），迫使迭代点从可行域外逼近可行边界
    """
    x = np.array(x0, dtype=float)
    sigma = sigma0
    n_fe = 0
    history = []
    t0 = time.perf_counter()

    for k in range(max_outer):
        def P(xx, sigma=sigma):
            pen = float(np.sum(h(xx) ** 2)) + float(np.sum(np.minimum(0.0, g(xx)) ** 2))
            return f(xx) + sigma * pen

        x, fe = bfgs_minimize(P, x)
        n_fe += fe
        viol = max_violation(x)
        history.append({"x": x.copy(), "f": f(x), "viol": viol, "sigma": sigma})
        print(f"  外点惩罚 第{k+1:2d}轮: sigma={sigma:12.2e}  "
              f"f={f(x):.8f}  最大违反={viol:.3e}  x={np.round(x, 6)}")
        if viol < tol:
            break
        sigma *= c

    elapsed = time.perf_counter() - t0
    return {"x": x, "f": f(x), "viol": max_violation(x), "fes": n_fe,
            "time": elapsed, "history": history, "outer": len(history)}


# ============================ 增广拉格朗日乘子法 ============================
def augmented_lagrangian(x0, lam0=None, mu0=None, c=10.0, max_outer=12, tol=1e-8):
    """
    增广拉格朗日乘子法 (ALM)
    L_A(x, lam, mu, sigma) = f(x)
        + sum_i lam_i * h_i + (sigma/2) * sum_i h_i^2
        + (1/(2*sigma)) * sum_j [ max(0, mu_j - sigma*g_j)^2 - mu_j^2 ]
    乘子更新：
        lam_i <- lam_i + sigma * h_i
        mu_j  <- max(0, mu_j - sigma * g_j)
    """
    x = np.array(x0, dtype=float)
    m = len(h(x0))
    p = len(g(x0))
    lam = np.zeros(m) if lam0 is None else np.array(lam0, dtype=float)
    mu = np.zeros(p) if mu0 is None else np.array(mu0, dtype=float)
    sigma = 1.0
    n_fe = 0
    history = []
    t0 = time.perf_counter()

    for k in range(max_outer):
        def L_A(xx, lam=lam, mu=mu, sigma=sigma):
            hv = h(xx); gv = g(xx)
            term1 = float(lam @ hv) + 0.5 * sigma * float(np.sum(hv ** 2))
            t = np.maximum(0.0, mu - sigma * gv)
            term2 = (float(np.sum(t ** 2)) - float(np.sum(mu ** 2))) / (2.0 * sigma)
            return f(xx) + term1 + term2

        x, fe = bfgs_minimize(L_A, x)
        n_fe += fe
        hv = h(x); gv = g(x)

        # ---- 乘子更新 ----
        lam = lam + sigma * hv
        mu = np.maximum(0.0, mu - sigma * gv)

        viol = max_violation(x)
        history.append({"x": x.copy(), "f": f(x), "viol": viol,
                        "sigma": sigma, "lam": lam.copy(), "mu": mu.copy()})
        print(f"  ALM      第{k+1:2d}轮: sigma={sigma:12.2e}  "
              f"f={f(x):.8f}  最大违反={viol:.3e}  x={np.round(x, 6)}")
        print(f"              乘子: lambda={np.round(lam, 6)}  mu={np.round(mu, 6)}")
        if viol < tol:
            break
        # 违反量下降不够快则增大罚参数
        if k > 0 and viol > 0.25 * history[-2]["viol"]:
            sigma *= c

    elapsed = time.perf_counter() - t0
    return {"x": x, "f": f(x), "viol": max_violation(x), "fes": n_fe,
            "time": elapsed, "history": history, "outer": len(history),
            "lam": lam, "mu": mu}


# ============================ 参考最优解（解析 + 数值校验） ============================
X_STAR = np.array([1.0, 1.0])
F_STAR = 2.0
LAM_STAR = -2.0
MU_STAR = np.array([4.0, 0.0])


def verify_reference():
    """数值校验解析最优解是否满足 KKT 条件"""
    x = X_STAR
    grad_f = numerical_grad(f, x)
    grad_h = numerical_grad(lambda z: h(z)[0], x)
    grad_g1 = numerical_grad(lambda z: g(z)[0], x)
    grad_g2 = numerical_grad(lambda z: g(z)[1], x)
    # 平稳性： ∇f + lambda*∇h - mu1*∇g1 - mu2*∇g2 = 0
    stationarity = grad_f + LAM_STAR * grad_h - MU_STAR[0] * grad_g1 - MU_STAR[1] * grad_g2
    return {
        "f": f(x), "h": h(x), "g": g(x),
        "stationarity": stationarity,
        "norm_stationarity": float(np.linalg.norm(stationarity)),
    }


# ============================ 实验主流程 ============================
def run_experiment():
    print("=" * 82)
    print("实验一 任务3：外点惩罚函数法 vs 增广拉格朗日乘子法")
    print("=" * 82)
    print("问题： min f(x) = (x1-2)^2 + x2^2")
    print("       s.t. h(x)  = x1 + x2 - 2 = 0")
    print("            g1(x) = 1 - x1 >= 0        (起作用约束)")
    print("            g2(x) = x2 - 0.2 >= 0      (不起作用约束)")

    chk = verify_reference()
    print(f"\n解析最优解：x* = {X_STAR},  f* = {F_STAR}")
    print(f"解析乘子：  lambda* = {LAM_STAR},  mu* = {MU_STAR}")
    print(f"KKT 数值校验：f(x*)={chk['f']:.10f}  h={np.round(chk['h'], 10)}  "
          f"g={np.round(chk['g'], 10)}")
    print(f"              平稳性残差 ||grad_f + lam*grad_h - mu*grad_g|| = "
          f"{chk['norm_stationarity']:.3e}\n")

    x0 = np.array([0.0, 0.0])
    print(f"公共初始点 x0 = {x0}\n")

    print("-" * 78)
    print("【方法一】外点惩罚函数法")
    print("-" * 78)
    r_epf = exterior_penalty(x0)

    print("\n" + "-" * 78)
    print("【方法二】增广拉格朗日乘子法 (ALM)")
    print("-" * 78)
    r_alm = augmented_lagrangian(x0)

    # ---------- 结果对比 ----------
    print("\n" + "=" * 82)
    print("结果对比")
    print("=" * 82)
    print(f"{'指标':<26}{'外点惩罚函数法':<28}{'增广拉格朗日乘子法':<28}")
    print("-" * 82)
    print(f"{'最优解 x*':<26}{str(np.round(r_epf['x'], 8)):<28}"
          f"{str(np.round(r_alm['x'], 8)):<28}")
    print(f"{'f(x*)':<26}{r_epf['f']:<28.8f}{r_alm['f']:<28.8f}")
    print(f"{'与理论解欧氏距离 ||x-x*||':<26}{np.linalg.norm(r_epf['x'] - X_STAR):<28.3e}"
          f"{np.linalg.norm(r_alm['x'] - X_STAR):<28.3e}")
    print(f"{'目标函数绝对误差':<26}{abs(r_epf['f'] - F_STAR):<28.3e}"
          f"{abs(r_alm['f'] - F_STAR):<28.3e}")
    print(f"{'最大约束违反量':<26}{r_epf['viol']:<28.3e}{r_alm['viol']:<28.3e}")
    print(f"{'外层迭代轮数':<26}{r_epf['outer']:<28}{r_alm['outer']:<28}")
    print(f"{'函数评价次数 FEs':<26}{r_epf['fes']:<28}{r_alm['fes']:<28}")
    print(f"{'运行时间 (s)':<26}{r_epf['time']:<28.4f}{r_alm['time']:<28.4f}")
    print(f"{'最终罚参数 sigma':<26}{r_epf['history'][-1]['sigma']:<28.2e}"
          f"{r_alm['history'][-1]['sigma']:<28.2e}")
    print(f"\nALM 收敛乘子：lambda = {np.round(r_alm['lam'], 6)},  "
          f"mu = {np.round(r_alm['mu'], 6)}")
    print(f"（理论乘子：   lambda = {LAM_STAR},  mu = {MU_STAR}）")

    # ---------- 绘图：迭代轨迹 ----------
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    xs = np.linspace(-0.5, 3.0, 500)
    ys = np.linspace(-0.5, 3.0, 500)
    X, Y = np.meshgrid(xs, ys)
    Z = (X - 2.0) ** 2 + Y ** 2

    for ax, (name, r, color) in zip(axes, [("外点惩罚函数法", r_epf, "r"),
                                           ("增广拉格朗日乘子法", r_alm, "b")]):
        cs = ax.contour(X, Y, Z, levels=30, cmap="Greys", linewidths=0.7)
        # 可行域：直线 x1+x2=2 上满足 x1<=1 且 x2>=0.2 的线段
        t = np.linspace(-1.0, 3.0, 200)
        seg_x, seg_y = t, 2.0 - t
        ok = (seg_x <= 1.0) & (seg_y >= 0.2)
        ax.plot(seg_x[ok], seg_y[ok], "g-", linewidth=6, alpha=0.6,
                label="可行域（线段）", zorder=2)
        ax.plot(seg_x, seg_y, "m--", linewidth=1.8, label="等式约束 h: x1+x2=2", zorder=2)
        ax.axvline(1.0, color="c", linewidth=1.8, label="g1 边界: x1=1")
        ax.axhline(0.2, color="orange", linewidth=1.8, label="g2 边界: x2=0.2")

        pts = np.array([hh["x"] for hh in r["history"]])
        ax.plot(pts[:, 0], pts[:, 1], f"{color}o-", markersize=8, linewidth=1.6,
                label="迭代点序列", zorder=5)
        ax.plot(pts[0, 0], pts[0, 1], "ks", markersize=11, label="初始点", zorder=5)
        ax.plot(X_STAR[0], X_STAR[1], "k*", markersize=18, label="理论最优解", zorder=6)
        ax.set_title(f"{name}（{r['outer']} 轮，FEs={r['fes']}）")
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
        ax.set_xlim(-0.5, 3.0); ax.set_ylim(-0.5, 3.0)
        ax.legend(fontsize=8, loc="upper left")
        fig.colorbar(cs, ax=ax, label="f(x)")

    plt.suptitle("约束优化迭代轨迹对比（绿线=可行域，虚线=等式约束，直线=不等式约束边界）",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig("exp1_task3_trajectory.png", dpi=150)
    print("\n[已保存] exp1_task3_trajectory.png")

    # ---------- 绘图：收敛曲线 ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for name, r, color in [("外点惩罚函数法", r_epf, "r"), ("增广拉格朗日乘子法", r_alm, "b")]:
        viols = [hh["viol"] for hh in r["history"]]
        fs = [abs(hh["f"] - F_STAR) for hh in r["history"]]
        sig = [hh["sigma"] for hh in r["history"]]
        axes[0].semilogy(np.arange(1, len(viols) + 1), viols, f"{color}o-",
                         linewidth=1.9, label=name)
        axes[1].semilogy(np.arange(1, len(fs) + 1), np.array(fs) + 1e-16, f"{color}o-",
                         linewidth=1.9, label=name)
        axes[2].semilogy(np.arange(1, len(sig) + 1), sig, f"{color}o-",
                         linewidth=1.9, label=name)

    axes[0].set_xlabel("外层迭代轮数"); axes[0].set_ylabel("最大约束违反量（对数）")
    axes[0].set_title("约束满足度收敛过程"); axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("外层迭代轮数"); axes[1].set_ylabel("|f(x) - f*|（对数）")
    axes[1].set_title("目标函数绝对误差收敛过程"); axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    axes[2].set_xlabel("外层迭代轮数"); axes[2].set_ylabel("罚参数 sigma（对数）")
    axes[2].set_title("罚参数增长过程（病态条件来源）"); axes[2].grid(True, which="both", alpha=0.3)
    axes[2].legend()
    plt.tight_layout()
    plt.savefig("exp1_task3_convergence.png", dpi=150)
    print("[已保存] exp1_task3_convergence.png")


if __name__ == "__main__":
    run_experiment()
