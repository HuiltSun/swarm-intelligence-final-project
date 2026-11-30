# -*- coding: utf-8 -*-
"""
实验一 经典最优化问题与数值求解方法
任务1：最速下降法 vs BFGS 拟牛顿法（Rosenbrock 香蕉函数）
任务2：Nelder-Mead 单纯形直接搜索法（Himmelblau 多模态函数）
任务3：外点惩罚函数法 vs 增广拉格朗日乘子法（ALM）
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs_exp1")
os.makedirs(FIG, exist_ok=True)


# ---------------- 评价次数计数器 ----------------
class Counter:
    """包装目标函数，统计函数评价次数(FEs)"""

    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        self.n += 1
        return self.f(x)

    def reset(self):
        self.n = 0


# ---------------- 测试函数 ----------------
def rosenbrock(x):
    """Rosenbrock 香蕉函数，全局最优 f(1,...,1)=0"""
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rosenbrock_grad(x):
    g = np.zeros_like(x)
    g[:-1] = -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1.0 - x[:-1])
    g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
    return g


def himmelblau(x):
    """Himmelblau 函数，4 个局部极小且最优值均为 0（多模态）"""
    return float((x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2)


# ---------------- Armijo 回溯线搜索 ----------------
def armijo(f, x, p, g, c=1e-4, rho=0.5, max_ls=60):
    alpha, f0 = 1.0, f(x)
    for _ in range(max_ls):
        fp = f(x + alpha * p)
        if fp <= f0 + c * alpha * float(g @ p):
            return alpha
        alpha *= rho
    return alpha


# ---------------- 任务1a：最速下降法 ----------------
def steepest_descent(f, grad, x0, max_iter=20000, tol=1e-10):
    x = np.array(x0, float)
    traj = [x.copy()]
    t0 = time.time()
    k = 0
    for k in range(1, max_iter + 1):
        g = grad(x)
        if np.linalg.norm(g) < tol:
            break
        alpha = armijo(f, x, -g, g)
        x = x - alpha * g
        traj.append(x.copy())
        if alpha < 1e-14:
            break
    return dict(x=x, f=f(x), iters=k, time=time.time() - t0,
                traj=np.array(traj), fe=f.n)


# ---------------- 任务1b：BFGS 拟牛顿法 ----------------
def bfgs(f, grad, x0, max_iter=1000, tol=1e-10):
    x = np.array(x0, float)
    n = x.size
    H = np.eye(n)                      # 逆 Hessian 近似
    traj = [x.copy()]
    g = grad(x)
    t0 = time.time()
    k = 0
    for k in range(1, max_iter + 1):
        if np.linalg.norm(g) < tol:
            break
        p = -H @ g                      # 拟牛顿搜索方向
        alpha = armijo(f, x, p, g)
        s = alpha * p
        x_new = x + s
        g_new = grad(x_new)
        traj.append(x_new.copy())
        y = g_new - g
        ys = float(y @ s)
        if ys > 1e-12:                  # 逆 Hessian 秩-2 更新
            rho = 1.0 / ys
            V = np.eye(n) - rho * np.outer(s, y)
            H = V @ H @ V.T + rho * np.outer(s, s)
        conv = np.linalg.norm(s) < tol
        x, g = x_new, g_new
        if conv:
            break
    return dict(x=x, f=f(x), iters=k, time=time.time() - t0,
                traj=np.array(traj), fe=f.n)


# ---------------- 任务2：Nelder-Mead 单纯形法 ----------------
def nelder_mead(f, x0, step=1.0, max_iter=3000, tol=1e-12, record=False):
    n = len(x0)
    simplex = [np.array(x0, float)]
    for i in range(n):
        p = np.array(x0, float)
        p[i] += step
        simplex.append(p)
    fs = [f(p) for p in simplex]
    stats = dict(reflect=0, expand=0, contract=0, shrink=0)
    history = []
    it = 0
    for it in range(1, max_iter + 1):
        order = np.argsort(fs)
        simplex = [simplex[i] for i in order]
        fs = [fs[i] for i in order]
        if record and it in (1, 3, 6, 12, 25, 50):
            history.append(np.array(simplex))
        if abs(fs[-1] - fs[0]) < tol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        # 反射
        xr = centroid + 1.0 * (centroid - simplex[-1])
        fr = f(xr)
        stats["reflect"] += 1
        if fs[0] <= fr < fs[-2]:
            simplex[-1], fs[-1] = xr, fr
        elif fr < fs[-2]:
            # 扩展
            xe = centroid + 2.0 * (centroid - simplex[-1])
            fe_ = f(xe)
            stats["expand"] += 1
            if fe_ < fr:
                simplex[-1], fs[-1] = xe, fe_
            else:
                simplex[-1], fs[-1] = xr, fr
        else:
            # 收缩
            xc = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(xc)
            stats["contract"] += 1
            if fc < fs[-1]:
                simplex[-1], fs[-1] = xc, fc
            else:
                # 压缩（向最优点收缩）
                for i in range(1, n + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    fs[i] = f(simplex[i])
                stats["shrink"] += 1
    order = np.argsort(fs)
    best = simplex[order[0]]
    return dict(x=best, f=min(fs), iters=it, stats=stats,
                history=history, fe=f.n)


# ---------------- 任务3：约束问题定义 ----------------
# min f(x) = (x1-2)^2 + (x2-2)^2
# s.t. g(x) = x1 + x2 - 2 <= 0
#      h(x) = x1 - x2 = 0
# 理论最优解 x* = (1, 1)，f* = 2
def f0(x):
    return (x[0] - 2) ** 2 + (x[1] - 2) ** 2


def g1(x):
    return x[0] + x[1] - 2.0


def h1(x):
    return x[0] - x[1]


def num_grad(f, eps=1e-7):
    """中心差分数值梯度"""

    def grad(x):
        x = np.asarray(x, float)
        g = np.zeros_like(x)
        for i in range(x.size):
            e = np.zeros_like(x)
            e[i] = eps
            g[i] = (f(x + e) - f(x - e)) / (2 * eps)
        return g

    return grad


def violation(x):
    return max(max(0.0, g1(x)), abs(h1(x)))


# ---------------- 任务3a：外点惩罚函数法 ----------------
def exterior_penalty(mu_seq, x0):
    x = np.array(x0, float)
    traj = [x.copy()]
    t0 = time.time()
    total_fe = 0
    for mu in mu_seq:
        phi = Counter(lambda z: f0(z) + mu * (max(0.0, g1(z)) ** 2 + h1(z) ** 2))
        res = bfgs(phi, num_grad(phi), x, max_iter=200)
        x = res["x"]
        total_fe += phi.n
        traj.append(x.copy())
    return dict(x=x, f=f0(x), viol=violation(x), time=time.time() - t0,
                fe=total_fe, traj=np.array(traj))


# ---------------- 任务3b：增广拉格朗日乘子法 (ALM) ----------------
def alm(x0, mu=1.0, lam_g=0.0, lam_h=0.0, beta=8.0, tol=1e-9, max_outer=60):
    x = np.array(x0, float)
    traj = [x.copy()]
    t0 = time.time()
    total_fe = 0
    outer = 0
    for outer in range(1, max_outer + 1):
        def L(z):
            pen_g = 0.5 * mu * max(0.0, g1(z) + lam_g / mu) ** 2 \
                    - 0.5 * lam_g ** 2 / mu          # Hestenes-Powell 不等式增广项
            pen_h = lam_h * h1(z) + 0.5 * mu * h1(z) ** 2
            return f0(z) + pen_g + pen_h

        Lc = Counter(L)
        x = bfgs(Lc, num_grad(Lc), x, max_iter=200)["x"]
        total_fe += Lc.n
        traj.append(x.copy())
        # 乘子更新
        lam_g = max(0.0, lam_g + mu * g1(x))
        lam_h = lam_h + mu * h1(x)
        if violation(x) < tol:
            break
        mu *= beta
    return dict(x=x, f=f0(x), viol=violation(x), iters=outer,
                time=time.time() - t0, fe=total_fe, traj=np.array(traj),
                lam_g=lam_g, lam_h=lam_h)


# ================= 主程序 =================
if __name__ == "__main__":
    print("=" * 70)
    print("任务1：最速下降法 vs BFGS（Rosenbrock，理论最优 x*=(1,1), f*=0）")
    print("=" * 70)
    x_inits = [np.array([-1.5, 2.0]), np.array([2.5, -1.0])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for j, x0 in enumerate(x_inits):
        c1, c2 = Counter(rosenbrock), Counter(rosenbrock)
        r_sd = steepest_descent(c1, rosenbrock_grad, x0)
        r_bf = bfgs(c2, rosenbrock_grad, x0)
        print(f"\n初始点 x0 = {x0}")
        print(f"  最速下降法: x={np.round(r_sd['x'], 6)}, f={r_sd['f']:.3e}, "
              f"迭代={r_sd['iters']}, FEs={r_sd['fe']}, 耗时={r_sd['time'] * 1e3:.1f} ms")
        print(f"  BFGS 法   : x={np.round(r_bf['x'], 6)}, f={r_bf['f']:.3e}, "
              f"迭代={r_bf['iters']}, FEs={r_bf['fe']}, 耗时={r_bf['time'] * 1e3:.1f} ms")
        # 绘图
        ax = axes[j]
        gx = np.linspace(-2, 2.5, 400)
        gy = np.linspace(-1.5, 3, 400)
        XX, YY = np.meshgrid(gx, gy)
        ZZ = np.zeros_like(XX)
        for a in range(XX.size):
            ZZ.flat[a] = rosenbrock(np.array([XX.flat[a], YY.flat[a]]))
        ax.contour(XX, YY, ZZ, levels=np.logspace(-2, 5, 25), cmap="viridis", alpha=0.6)
        ax.plot(r_sd["traj"][:, 0], r_sd["traj"][:, 1], ".-", ms=3, lw=1,
                label=f"最速下降 ({r_sd['iters']} iter)")
        ax.plot(r_bf["traj"][:, 0], r_bf["traj"][:, 1], ".-", ms=3, lw=1,
                label=f"BFGS ({r_bf['iters']} iter)")
        ax.plot(1, 1, "r*", ms=14)
        ax.set_title(f"x0={x0}")
        ax.legend()
    axes[0].set_ylabel("x2")
    axes[1].set_xlabel("x1")
    fig.suptitle("任务1：Rosenbrock 函数上最速下降法与 BFGS 寻优轨迹")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task1_sd_bfgs.png"), dpi=130)
    plt.close(fig)

    print("\n" + "=" * 70)
    print("任务2：Nelder-Mead 单纯形法（Himmelblau 多模态函数，最优值 0）")
    print("=" * 70)
    for x0 in [np.array([0.0, 0.0]), np.array([-1.0, 2.0])]:
        c = Counter(himmelblau)
        r = nelder_mead(c, x0, step=1.5, record=True)
        print(f"\n初始点 x0 = {x0}")
        print(f"  最优解 x={np.round(r['x'], 6)}, f={r['f']:.3e}, 迭代={r['iters']}, FEs={r['fe']}")
        print(f"  单纯形几何操作统计: {r['stats']}")
        fig, ax = plt.subplots(figsize=(7, 6))
        gx = np.linspace(-3, 4, 400)
        XX, YY = np.meshgrid(gx, gx)
        ZZ = np.zeros_like(XX)
        for a in range(XX.size):
            ZZ.flat[a] = himmelblau(np.array([XX.flat[a], YY.flat[a]]))
        ax.contourf(XX, YY, np.log10(ZZ + 1e-12), levels=30, cmap="turbo", alpha=0.75)
        marks = ["o-", "s-", "^-", "d-", "P-", "X-"]
        for k, simp in enumerate(r["history"]):
            s = np.vstack([simp, simp[0]])
            ax.plot(s[:, 0], s[:, 1], marks[k % len(marks)], ms=4,
                    label=f"第 {[1, 3, 6, 12, 25, 50][k]} 次迭代")
        ax.plot(r["x"][0], r["x"][1], "w*", ms=16)
        ax.set_title(f"任务2：单纯形迭代形变过程 (x0={x0})")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"task2_nm_{x0[0]:.0f}_{x0[1]:.0f}.png"), dpi=130)
        plt.close(fig)

    print("\n" + "=" * 70)
    print("任务3：约束优化  外点惩罚法 vs 增广拉格朗日乘子法")
    print("  min (x1-2)^2+(x2-2)^2  s.t. x1+x2-2<=0, x1-x2=0")
    print("  理论最优 x*=(1,1), f*=2")
    print("=" * 70)
    x0 = np.array([2.5, 2.5])
    r_pen = exterior_penalty([1, 10, 100, 1000, 1e4, 1e5], x0)
    r_alm = alm(x0)
    xstar = np.array([1.0, 1.0])
    print(f"\n外点惩罚法 : x={np.round(r_pen['x'], 6)}, f={r_pen['f']:.6f}, "
          f"约束违反={r_pen['viol']:.2e}, FEs={r_pen['fe']}, 耗时={r_pen['time'] * 1e3:.1f} ms")
    print(f"  解与理论最优欧氏距离 = {np.linalg.norm(r_pen['x'] - xstar):.3e}, "
          f"目标误差 = {abs(r_pen['f'] - 2):.3e}")
    print(f"增广拉格朗日: x={np.round(r_alm['x'], 6)}, f={r_alm['f']:.6f}, "
          f"约束违反={r_alm['viol']:.2e}, 外层迭代={r_alm['iters']}, "
          f"lam_g={r_alm['lam_g']:.4f}, lam_h={r_alm['lam_h']:.4f}, "
          f"FEs={r_alm['fe']}, 耗时={r_alm['time'] * 1e3:.1f} ms")
    print(f"  解与理论最优欧氏距离 = {np.linalg.norm(r_alm['x'] - xstar):.3e}, "
          f"目标误差 = {abs(r_alm['f'] - 2):.3e}")

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    gx = np.linspace(-0.5, 3.5, 300)
    XX, YY = np.meshgrid(gx, gx)
    ZZ = (XX - 2) ** 2 + (YY - 2) ** 2
    ax.contourf(XX, YY, ZZ, levels=25, cmap="viridis", alpha=0.6)
    ax.plot(gx, 2 - gx, "w--", lw=2, label=r"$x_1+x_2-2=0$")
    ax.plot(gx, gx, "c--", lw=2, label=r"$x_1-x_2=0$")
    ax.fill_between(gx, 2 - gx, 4, color="white", alpha=0.25)
    ax.plot(r_pen["traj"][:, 0], r_pen["traj"][:, 1], ".-", color="orange",
            ms=5, label="外点惩罚法迭代点")
    ax.plot(r_alm["traj"][:, 0], r_alm["traj"][:, 1], ".-", color="red",
            ms=5, label="ALM 迭代点")
    ax.plot(1, 1, "w*", ms=16)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("任务3：惩罚函数法与增广拉格朗日法迭代轨迹")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "task3_penalty_alm.png"), dpi=130)
    plt.close(fig)

    print("\n所有图像已保存至", FIG)
