"""
实验五 任务1：经典差分进化算法（DE/rand/1/bin）实现与关键参数敏感度分析

算法机制
--------
DE 通过种群个体间的**向量差分**构造变异方向，再经二项式交叉与贪心选择进化：

    1. 变异（mutation，策略 rand/1）
         v_i = x_r1 + F * (x_r2 - x_r3)
       其中 r1, r2, r3 为随机选取的互不相同的个体下标（均不等于 i），
       F ∈ [0.1, 1.2] 为变异缩放因子，控制差分向量的放大倍数。
       —— 差分向量 (x_r2 - x_r3) 是 DE 的核心：它自动携带了种群当前的
          "尺度与方向"信息，因此无需人工设定步长，具有尺度自适应特性。

    2. 交叉（crossover，bin 二项式交叉）
         u_i[d] = v_i[d]  若 rand() < CR 或 d == d_rand
                  x_i[d]  否则
       d_rand 为随机强制维，保证试验向量至少有一维来自变异向量。
       CR ∈ [0.1, 0.9] 为交叉概率。

    3. 选择（selection，贪心）
         x_i' = u_i  若 f(u_i) <= f(x_i)，否则保留 x_i
       —— 严格贪心保证种群最优值单调不增。

参数敏感度分析
--------------
系统性扫描 F ∈ {0.1, 0.3, 0.5, 0.7, 0.9, 1.2} 与 CR ∈ {0.1, 0.3, 0.5, 0.7, 0.9}，
观察两者对收敛速度与早熟停滞的影响。理论上：
    - F 过小 → 差分步长不足，种群多样性衰减快，易早熟停滞；
    - F 过大 → 扰动过强，收敛精度下降（甚至在最优附近来回震荡）；
    - CR 过大 → 试验向量过多继承变异向量，探索性强但稳定性差；
    - CR 过小 → 试验向量几乎等同父代，进化停滞。
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import BENCHMARKS, evaluate_algorithm, resample_curve

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 成功阈值：衡量"是否成功收敛到可接受的精度"
# 因各函数的取值尺度差异巨大，统一使用 1e-8 会使多峰函数全为 0（失去区分度），
# 故按函数特性设定各自的成功判据（阈值经实测校准，详见 exp5_task3_comparison.py）：
#   Sphere     1e-8   单峰，可达到机器精度量级
#   Rosenbrock 1e2    30 维病态谷，f<100 表示已成功沿谷底推进
#   Ackley     1e-6   多峰但谷底平坦，可达到较高精度
#   Rastrigin  1.0    Rastrigin 局部极值间隔约为 1，f<1 表示已进入全局最优盆地
#   Griewank   1e-8   多峰但全局结构良好
SUCCESS_THR = {
    "Sphere": 1e-8,
    "Rosenbrock": 1e2,
    "Ackley": 1e-6,
    "Rastrigin": 1.0,
    "Griewank": 1e-8,
}


def apply_boundary(X, lb, ub, rng):
    """
    边界处理：随机重初始化越界分量

    注意：必须使用传入的 rng 而非全局 np.random，否则结果将依赖于
    全局随机数状态（即与调用顺序、之前运行过的实验有关），
    无法仅由种子复现。
    """
    out = X.copy()
    bad = (out < lb) | (out > ub)
    if bad.any():
        out[bad] = rng.uniform(lb, ub, size=int(bad.sum()))
    return out


# ============================ 差分进化算法（DE/rand/1/bin） ============================
def de(f_batch, dim, lb, ub, np_pop=50, max_fes=60000,
       F=0.5, CR=0.9, seed=None):
    """
    经典差分进化算法 DE/rand/1/bin

    参数：
        np_pop  : 种群规模
        F       : 变异缩放因子
        CR      : 交叉概率
        max_fes : 函数评价次数预算
    返回：
        f       : 最终最优值
        curve   : 最优值收敛序列
        fe_curve: 与 curve 对应的 FEs
        time    : 耗时
    """
    rng = np.random.default_rng(seed)

    # ---- 1) 初始化种群（均匀随机） ----
    X = rng.uniform(lb, ub, size=(np_pop, dim))
    fit = f_batch(X)
    n_fe = np_pop

    best_idx = int(np.argmin(fit))
    best_f = float(fit[best_idx])
    best_x = X[best_idx].copy()

    curve, fe_curve = [best_f], [n_fe]
    t0 = time.perf_counter()

    while n_fe < max_fes:
        # ---- 2) 变异：rand/1 策略 v_i = x_r1 + F*(x_r2 - x_r3) ----
        # 对每个个体 i，随机抽取三个互不相同的下标，且均不等于 i
        idx = np.arange(np_pop)
        r1 = np.empty(np_pop, dtype=int)
        r2 = np.empty(np_pop, dtype=int)
        r3 = np.empty(np_pop, dtype=int)
        for i in range(np_pop):
            pool = np.delete(idx, i)
            r1[i], r2[i], r3[i] = rng.choice(pool, size=3, replace=False)

        V = X[r1] + F * (X[r2] - X[r3])

        # ---- 3) 二项式交叉 ----
        cross = rng.random((np_pop, dim)) < CR
        # 强制每个试验向量至少有一维来自变异向量
        forced = rng.integers(0, dim, size=np_pop)
        cross[np.arange(np_pop), forced] = True

        U = np.where(cross, V, X)
        U = apply_boundary(U, lb, ub, rng)

        # ---- 4) 贪心选择 ----
        u_fit = f_batch(U)
        n_fe += np_pop

        better = u_fit <= fit
        X = np.where(better[:, None], U, X)
        fit = np.where(better, u_fit, fit)

        cur_best = float(np.min(fit))
        if cur_best < best_f:
            best_f = cur_best
            best_x = X[int(np.argmin(fit))].copy()

        curve.append(best_f)
        fe_curve.append(n_fe)

    return {
        "x": best_x, "f": best_f,
        "curve": np.array(curve), "fe_curve": np.array(fe_curve),
        "fes": n_fe, "time": time.perf_counter() - t0,
    }


# ============================ 参数敏感度扫描 ============================
def scan_parameters(f_batch, dim, lb, ub, func_name,
                    F_grid, CR_grid, n_runs=10, max_fes=60000):
    """扫描 (F, CR) 网格，返回平均最优值与成功率的二维矩阵"""
    mean_mat = np.zeros((len(F_grid), len(CR_grid)))
    std_mat = np.zeros_like(mean_mat)
    succ_mat = np.zeros_like(mean_mat)

    succ_thr = SUCCESS_THR.get(func_name, 1e-8)
    for i, F in enumerate(F_grid):
        for j, CR in enumerate(CR_grid):
            finals = []
            for r in range(n_runs):
                res = de(f_batch, dim, lb, ub, F=F, CR=CR,
                         max_fes=max_fes, seed=5000 + r)
                finals.append(res["f"])
            finals = np.array(finals)
            mean_mat[i, j] = np.mean(finals)
            std_mat[i, j] = np.std(finals)
            # 成功率：达到该函数成功阈值的比例（衡量是否成功收敛而非停滞）
            succ_mat[i, j] = 100.0 * np.mean(finals < succ_thr)
    return mean_mat, std_mat, succ_mat


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 30
    MAX_FES = 60000
    grid = np.arange(0, MAX_FES + 1, 500)

    print("=" * 104)
    print("实验五 任务1：经典差分进化算法（DE/rand/1/bin）实现与参数敏感度分析")
    print("=" * 104)
    print(f"参数：种群规模 50，FEs 预算 {MAX_FES}，维度 30，独立运行 {N_RUNS} 次")
    print(f"基准参数：F=0.5，CR=0.9")
    print("=" * 104)

    targets = ["Sphere", "Rosenbrock", "Ackley", "Rastrigin", "Griewank"]

    # ---------- 基准性能 ----------
    print(f"\n{'函数':<12}{'均值':<18}{'标准差':<18}{'最优':<18}"
          f"{'成功率(%)':<14}{'耗时(s)':<12}")
    print("-" * 104)

    base_results = {}
    for fname in targets:
        cfg = BENCHMARKS[fname]
        r = evaluate_algorithm(
            lambda s, c=cfg: de(c["f_batch"], c["dim"], c["lb"], c["ub"],
                                max_fes=MAX_FES, seed=s),
            n_runs=N_RUNS, grid=grid, opt=cfg["opt"],
            thr=SUCCESS_THR[fname])
        base_results[fname] = r
        print(f"{fname:<12}{r['mean']:<18.6e}{r['std']:<18.6e}"
              f"{r['best']:<18.6e}{r['success_rate']:<14.1f}{r['mean_time']:<12.3f}")

    # ---------- 参数敏感度扫描 ----------
    F_grid = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
    CR_grid = [0.1, 0.3, 0.5, 0.7, 0.9]

    print("\n" + "=" * 104)
    print("【参数敏感度分析】F 与 CR 网格扫描（10 次运行均值，log10 尺度）")
    print("=" * 104)

    scan_results = {}
    for fname in ["Sphere", "Rastrigin"]:
        cfg = BENCHMARKS[fname]
        mean_mat, std_mat, succ_mat = scan_parameters(
            cfg["f_batch"], cfg["dim"], cfg["lb"], cfg["ub"], fname,
            F_grid, CR_grid, n_runs=10, max_fes=MAX_FES)
        scan_results[fname] = {"mean": mean_mat, "std": std_mat,
                               "succ": succ_mat}

        print(f"\n--- {fname}：log10(平均最优值) ---")
        print(f"{'F\\CR':<8}" + "".join(f"{cr:<12}" for cr in CR_grid))
        print("-" * (8 + 12 * len(CR_grid)))
        for i, F in enumerate(F_grid):
            print(f"{F:<8}" + "".join(f"{np.log10(mean_mat[i, j] + 1e-30):<12.2f}"
                                      for j in range(len(CR_grid))))

        print(f"\n--- {fname}：成功率（达到 {SUCCESS_THR[fname]:g} 的比例 %）---")
        print(f"{'F\\CR':<8}" + "".join(f"{cr:<12}" for cr in CR_grid))
        print("-" * (8 + 12 * len(CR_grid)))
        for i, F in enumerate(F_grid):
            print(f"{F:<8}" + "".join(f"{succ_mat[i, j]:<12.0f}"
                                      for j in range(len(CR_grid))))

    # ---------- 绘图 ----------
    # (1) 基准收敛曲线
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    ax = axes[0]
    for fname in targets:
        ax.semilogy(grid, base_results[fname]["curve"] + 1e-16,
                    linewidth=1.8, label=fname)
    ax.set_xlabel("函数评价次数 FEs"); ax.set_ylabel("最优适应度（对数）")
    ax.set_title("DE/rand/1/bin 在 5 个基准函数上的收敛曲线（30 次平均）")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    data = [np.log10(base_results[f]["all"] + 1e-16) for f in targets]
    bp = ax.boxplot(data, tick_labels=targets, patch_artist=True, widths=0.55)
    for patch in bp["boxes"]:
        patch.set_facecolor("tab:blue"); patch.set_alpha(0.55)
    ax.set_ylabel("log10(最终最优适应度)")
    ax.set_title(f"{N_RUNS} 次独立运行结果分布")
    ax.grid(True, alpha=0.3)

    plt.suptitle("实验五 任务1：差分进化算法基准性能", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp5_task1_de_baseline.png", dpi=150)
    print("\n[已保存] exp5_task1_de_baseline.png")

    # (2) 参数敏感度热力图
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for col, fname in enumerate(["Sphere", "Rastrigin"]):
        sr = scan_results[fname]

        ax = axes[0, col]
        im = ax.imshow(np.log10(sr["mean"] + 1e-30), cmap="viridis_r",
                       aspect="auto")
        ax.set_xticks(range(len(CR_grid))); ax.set_xticklabels(CR_grid)
        ax.set_yticks(range(len(F_grid))); ax.set_yticklabels(F_grid)
        ax.set_xlabel("交叉概率 CR"); ax.set_ylabel("变异缩放因子 F")
        ax.set_title(f"{fname}：log10(平均最优值)\n越暗越好")
        fig.colorbar(im, ax=ax)
        # 标注数值
        for i in range(len(F_grid)):
            for j in range(len(CR_grid)):
                v = np.log10(sr["mean"][i, j] + 1e-30)
                ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                        color="white" if v < -6 else "black", fontsize=9)

        ax = axes[1, col]
        im = ax.imshow(sr["succ"], cmap="Greens", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(CR_grid))); ax.set_xticklabels(CR_grid)
        ax.set_yticks(range(len(F_grid))); ax.set_yticklabels(F_grid)
        ax.set_xlabel("交叉概率 CR"); ax.set_ylabel("变异缩放因子 F")
        ax.set_title(f"{fname}：成功率（达到 {SUCCESS_THR[fname]:g} 的比例 %）")
        fig.colorbar(im, ax=ax)
        for i in range(len(F_grid)):
            for j in range(len(CR_grid)):
                ax.text(j, i, f"{sr['succ'][i, j]:.0f}", ha="center",
                        va="center",
                        color="white" if sr["succ"][i, j] > 50 else "black",
                        fontsize=9)

    plt.suptitle("实验五 任务1：DE 关键参数 F 与 CR 的敏感度热力图", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp5_task1_de_sensitivity.png", dpi=150)
    print("[已保存] exp5_task1_de_sensitivity.png")

    # (3) 单参数边际效应曲线
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))

    ax = axes[0]
    for fname in ["Sphere", "Rastrigin"]:
        sr = scan_results[fname]
        # 固定 CR=0.9（基准值），观察 F 的边际影响
        j0 = CR_grid.index(0.9)
        ax.semilogy(F_grid, sr["mean"][:, j0] + 1e-16, "o-", linewidth=1.8,
                    markersize=7, label=f"{fname}（CR=0.9 固定）")
    ax.set_xlabel("变异缩放因子 F"); ax.set_ylabel("平均最优值（对数）")
    ax.set_title("F 的边际效应（固定 CR=0.9）")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    for fname in ["Sphere", "Rastrigin"]:
        sr = scan_results[fname]
        # 固定 F=0.5（基准值），观察 CR 的边际影响
        i0 = F_grid.index(0.5)
        ax.semilogy(CR_grid, sr["mean"][i0, :] + 1e-16, "s-", linewidth=1.8,
                    markersize=7, label=f"{fname}（F=0.5 固定）")
    ax.set_xlabel("交叉概率 CR"); ax.set_ylabel("平均最优值（对数）")
    ax.set_title("CR 的边际效应（固定 F=0.5）")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

    plt.suptitle("实验五 任务1：DE 参数边际效应分析", fontsize=14)
    plt.tight_layout()
    plt.savefig("exp5_task1_de_marginal.png", dpi=150)
    print("[已保存] exp5_task1_de_marginal.png")

    # ---------- 结论 ----------
    print("\n" + "-" * 104)
    print("参数敏感度结论（基于网格扫描）")
    print("-" * 104)
    for fname in ["Sphere", "Rastrigin"]:
        sr = scan_results[fname]
        i_best, j_best = np.unravel_index(np.argmin(sr["mean"]), sr["mean"].shape)
        i_worst, j_worst = np.unravel_index(np.argmax(sr["mean"]), sr["mean"].shape)
        print(f"{fname}：")
        print(f"  最优参数组合  F={F_grid[i_best]}, CR={CR_grid[j_best]}  "
              f"-> 平均最优值 {sr['mean'][i_best, j_best]:.4e}")
        print(f"  最差参数组合  F={F_grid[i_worst]}, CR={CR_grid[j_worst]}  "
              f"-> 平均最优值 {sr['mean'][i_worst, j_worst]:.4e}")
        print(f"  两者相差 {sr['mean'][i_worst, j_worst] / max(sr['mean'][i_best, j_best], 1e-30):.2e} 倍")

    print("""
机理解释
========
1. F 的影响（变异缩放因子）
   - F 过小（如 0.1）：差分向量被压缩，变异步长不足，种群迅速向当前最优
     附近聚集，多样性衰减过快，在 Rastrigin 这类多峰函数上极易早熟停滞。
   - F 适中（0.3~0.7）：差分步长与种群散布程度匹配，既能维持探索又能逐步收敛。
   - F 过大（如 1.2）：扰动过强，即使接近最优解也会被大幅推离，
     导致收敛精度下降、后期在最优附近震荡。

2. CR 的影响（交叉概率）
   - CR 过小：试验向量几乎完全继承父代，仅一维（强制维）发生变异，
     进化步长受限，收敛缓慢。
   - CR 适中（0.5~0.9）：在继承父代优良结构与引入变异信息之间取得平衡。
   - CR 过大（接近 1）：试验向量几乎完全取自变异向量，探索性强、
     但破坏了父代已有的优良结构，方差增大，稳定性下降。

3. 两参数的耦合性
   网格扫描显示最优 (F, CR) 组合因问题而异：
   - Sphere 等单峰平滑函数对参数不敏感，较大 CR 配合中等 F 即可快速收敛；
   - Rastrigin 等多峰函数需要适中的 F 以维持多样性，避免过早陷入局部极值。
   这说明 DE 的参数选择不存在通用最优值，需针对问题特性调优，
   这也是自适应 DE 变体（如 jDE、SaDE）的动机所在。
""")


if __name__ == "__main__":
    run_experiment()
