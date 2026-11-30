"""
实验二 任务3：离散二元粒子群（BPSO）求解 0-1 背包问题

问题描述：
    给定 n 件物品，第 i 件物品重量 w_i、价值 p_i，背包容量 C。
    选择物品子集使得在总重量不超过 C 的前提下总价值最大：
        max  sum_i p_i * x_i
        s.t. sum_i w_i * x_i <= C,   x_i ∈ {0, 1}

算法要点：
    1. Sigmoid 映射：速度 v 通过 S(v)=1/(1+e^{-v}) 映射为取 1 的概率，
       位置更新 x_i = 1 if rand() < S(v_i) else 0，实现连续速度到二元决策的桥接。
    2. 修复机制：对超重解按 价值/重量比 从小到大删除物品，保证可行性。
    3. 与动态规划（DP）精确最优解对比，统计 30 次独立运行的成功率。

评价指标：最优价值、平均价值、达到精确最优的成功率、收敛速度（FEs）
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 0-1 背包问题实例 ============================
def generate_knapsack(n_items=50, capacity_ratio=0.5, seed=42):
    """随机生成 0-1 背包实例（重量、价值相关，模拟更真实的强耦合情形）"""
    rng = np.random.default_rng(seed)
    weights = rng.integers(1, 31, size=n_items).astype(float)
    # 价值与重量正相关但带噪声，避免"贪心即可最优"
    values = np.round(weights * rng.uniform(0.8, 2.5, size=n_items)
                      + rng.normal(0, 3, size=n_items)).clip(1, None)
    capacity = float(np.sum(weights) * capacity_ratio)
    return weights, values, capacity


def dp_optimal(weights, values, capacity):
    """动态规划求 0-1 背包精确最优解（容量取整）"""
    C = int(np.floor(capacity))
    W = weights.astype(int)
    n = len(W)
    dp = np.zeros(C + 1)
    for i in range(n):
        wi, vi = W[i], values[i]
        if wi > C:
            continue
        # 逆序遍历保证每件物品只取一次
        for c in range(C, wi - 1, -1):
            if dp[c - wi] + vi > dp[c]:
                dp[c] = dp[c - wi] + vi
    return float(dp[C])


def total_weight(x, weights):
    return float(np.sum(x * weights))


def total_value(x, values):
    return float(np.sum(x * values))


def repair(x, weights, values, capacity):
    """修复超重解：按 价值/重量比 升序删除物品，直到满足容量约束"""
    x = x.copy()
    tw = total_weight(x, weights)
    if tw <= capacity:
        return x
    # 计算比值，只考虑被选中的物品
    selected = np.where(x > 0)[0]
    ratio = values[selected] / np.maximum(weights[selected], 1e-9)
    order = selected[np.argsort(ratio)]          # 比值小的先删
    for idx in order:
        if tw <= capacity:
            break
        x[idx] = 0
        tw -= weights[idx]
    return x


# ============================ 二元粒子群算法 (BPSO) ============================
def bpso(weights, values, capacity, n_pop=40, max_iter=300,
         w_start=0.9, w_end=0.4, c1=2.0, c2=2.0, v_max=6.0,
         seed=None, use_repair=True):
    """
    BPSO 求解 0-1 背包
    速度沿用连续 PSO 更新式，位置通过 Sigmoid 函数概率化离散化。
    """
    rng = np.random.default_rng(seed)
    n = len(weights)

    # ---- 初始化：位置为 0/1 向量，速度在 [-v_max, v_max] ----
    X = (rng.random((n_pop, n)) < 0.5).astype(float)
    if use_repair:
        X = np.array([repair(x, weights, values, capacity) for x in X])
    V = rng.uniform(-v_max, v_max, size=(n_pop, n))

    n_fe = 0

    def evaluate(pop):
        """评价种群；不可行解施加惩罚（用修复后的可行解价值 + 惩罚项）"""
        vals = np.zeros(len(pop))
        for i, x in enumerate(pop):
            if use_repair:
                xr = repair(x, weights, values, capacity)
                vals[i] = total_value(xr, values)
            else:
                tv = total_value(x, values)
                over = max(0.0, total_weight(x, weights) - capacity)
                vals[i] = tv - 1e5 * over       # 惩罚函数法
        return vals

    fit = evaluate(X); n_fe += n_pop

    pbest = X.copy()
    pbest_fit = fit.copy()
    gi = int(np.argmax(pbest_fit))
    gbest = pbest[gi].copy()
    gbest_fit = float(pbest_fit[gi])

    curve = [gbest_fit]
    diversity = [float(np.mean(np.std(X, axis=0)))]

    for it in range(max_iter):
        w = w_start - (w_start - w_end) * it / max(max_iter - 1, 1)
        r1 = rng.random((n_pop, n))
        r2 = rng.random((n_pop, n))

        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -v_max, v_max)

        # ---- Sigmoid 映射：把连续速度转成取 1 的概率 ----
        S = 1.0 / (1.0 + np.exp(-V))
        X = (rng.random((n_pop, n)) < S).astype(float)

        if use_repair:
            X = np.array([repair(x, weights, values, capacity) for x in X])

        fit = evaluate(X); n_fe += n_pop

        better = fit > pbest_fit                     # 背包是最大化问题
        pbest[better] = X[better]
        pbest_fit[better] = fit[better]

        gi = int(np.argmax(pbest_fit))
        if pbest_fit[gi] > gbest_fit:
            gbest_fit = float(pbest_fit[gi])
            gbest = pbest[gi].copy()

        curve.append(gbest_fit)
        diversity.append(float(np.mean(np.std(X, axis=0))))

    return {
        "x": gbest, "f": gbest_fit, "fes": n_fe,
        "curve": np.array(curve), "diversity": np.array(diversity),
        "weight": total_weight(gbest, weights),
    }


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 30
    weights, values, capacity = generate_knapsack(n_items=50, capacity_ratio=0.5, seed=42)
    opt = dp_optimal(weights, values, capacity)

    print("=" * 96)
    print("实验二 任务3：离散二元粒子群（BPSO）求解 0-1 背包问题")
    print("=" * 96)
    print(f"问题规模：物品数 n = {len(weights)}，背包容量 C = {capacity:.0f}")
    print(f"物品总重量 = {np.sum(weights):.0f}，总价值 = {np.sum(values):.0f}")
    print(f"动态规划（DP）精确最优价值 = {opt:.0f}")
    print(f"\nBPSO 参数：种群规模 40，最大迭代 300，w: 0.9->0.4，c1=c2=2.0，v_max=6.0")
    print(f"独立运行次数：{N_RUNS}\n")

    # ---------- 对比：有/无修复机制 ----------
    print("-" * 96)
    print("【消融对比】Sigmoid 映射 + 修复机制  vs  Sigmoid 映射 + 惩罚函数")
    print("-" * 96)
    print(f"{'方案':<32}{'最优价值':<14}{'平均价值':<16}{'标准差':<14}"
          f"{'平均FEs':<12}{'命中DP最优率':<14}")
    print("-" * 96)

    summary = {}
    for use_repair, label in [(True, "BPSO + 修复机制"),
                              (False, "BPSO + 惩罚函数法")]:
        finals, fes_list, curves, divs = [], [], [], []
        n_hit = 0
        for r in range(N_RUNS):
            res = bpso(weights, values, capacity, seed=3000 + r, use_repair=use_repair)
            finals.append(res["f"])
            fes_list.append(res["fes"])
            curves.append(res["curve"])
            divs.append(res["diversity"])
            if res["f"] >= opt - 1e-9:
                n_hit += 1
        finals = np.array(finals)
        summary[use_repair] = {
            "mean": float(np.mean(finals)), "std": float(np.std(finals)),
            "best": float(np.max(finals)), "worst": float(np.min(finals)),
            "hit_rate": 100.0 * n_hit / N_RUNS,
            "mean_fes": float(np.mean(fes_list)),
            "curve_mean": np.mean(np.array(curves), axis=0),
            "curve_best": np.max(np.array(curves), axis=0),
            "div_mean": np.mean(np.array(divs), axis=0),
            "finals": finals,
        }
        s = summary[use_repair]
        print(f"{label:<32}{s['best']:<14.0f}{s['mean']:<16.2f}{s['std']:<14.2f}"
              f"{s['mean_fes']:<12.0f}{s['hit_rate']:<14.1f}")

    # ---------- 最优解明细 ----------
    best_res = bpso(weights, values, capacity, seed=3000, use_repair=True)
    print("\n" + "-" * 96)
    print("【最优解明细】（修复机制方案，第 1 次运行）")
    print("-" * 96)
    sel = np.where(best_res["x"] > 0)[0]
    print(f"选中物品编号：{[int(i) for i in sel]}")
    print(f"选中物品数：{len(sel)} / {len(weights)}")
    print(f"总重量：{best_res['weight']:.0f} / 容量 {capacity:.0f}"
          f"（利用率 {100 * best_res['weight'] / capacity:.1f}%）")
    print(f"总价值：{best_res['f']:.0f}（DP 精确最优 {opt:.0f}，"
          f"相对误差 {100 * abs(best_res['f'] - opt) / opt:.4f}%）")

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    colors = {True: "tab:blue", False: "tab:orange"}
    labels = {True: "BPSO + 修复机制", False: "BPSO + 惩罚函数法"}

    ax = axes[0]
    for ur in (True, False):
        ax.plot(np.arange(len(summary[ur]["curve_mean"])),
                summary[ur]["curve_mean"], color=colors[ur], linewidth=1.9,
                label=labels[ur] + "（30 次平均）")
    ax.axhline(opt, color="k", linestyle="--", linewidth=1.6,
               label=f"DP 精确最优 = {opt:.0f}")
    ax.set_xlabel("迭代次数"); ax.set_ylabel("当前最优总价值")
    ax.set_title("收敛曲线对比")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    for ur in (True, False):
        ax.plot(np.arange(len(summary[ur]["div_mean"])),
                summary[ur]["div_mean"], color=colors[ur], linewidth=1.9,
                label=labels[ur])
    ax.set_xlabel("迭代次数"); ax.set_ylabel("种群平均标准差（多样性）")
    ax.set_title("种群多样性衰减曲线")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    ax = axes[2]
    data = [summary[ur]["finals"] for ur in (True, False)]
    bp = ax.boxplot(data, tick_labels=["修复机制", "惩罚函数法"],
                    patch_artist=True, widths=0.5)
    for patch, ur in zip(bp["boxes"], (True, False)):
        patch.set_facecolor(colors[ur]); patch.set_alpha(0.55)
    ax.axhline(opt, color="k", linestyle="--", linewidth=1.6, label="DP 精确最优")
    ax.set_ylabel("最终总价值")
    ax.set_title(f"30 次独立运行结果分布")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    plt.suptitle("实验二 任务3：BPSO 求解 0-1 背包问题", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp2_task3_bpso_knapsack.png", dpi=150)
    print("\n[已保存] exp2_task3_bpso_knapsack.png")

    # ---------- 物品选择可视化 ----------
    fig, ax = plt.subplots(figsize=(14, 5.5))
    idx = np.arange(len(weights))
    ax.bar(idx, weights, color=np.where(best_res["x"] > 0, "tab:blue", "lightgray"),
           alpha=0.85, label="物品重量（蓝色=被选中）")
    ax2 = ax.twinx()
    ax2.plot(idx, values, "r^--", markersize=5, linewidth=1.2, alpha=0.7,
             label="物品价值")
    ax.set_xlabel("物品编号"); ax.set_ylabel("重量")
    ax2.set_ylabel("价值")
    ax.set_title(f"BPSO 最优选择方案（选中 {len(sel)} 件，总重量 "
                 f"{best_res['weight']:.0f}/{capacity:.0f}，总价值 {best_res['f']:.0f}）")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("exp2_task3_knapsack_selection.png", dpi=150)
    print("[已保存] exp2_task3_knapsack_selection.png")

    return summary


if __name__ == "__main__":
    run_experiment()
