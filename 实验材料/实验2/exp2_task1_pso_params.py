"""
实验二 任务1：连续空间 PSO 实现与核心参数机制对比
线性递减惯性权重策略 (w-PSO)  vs  Clerc 约束系数机制 (CF-PSO)

测试函数：Sphere（单峰）与 Rastrigin（复杂多峰）
评价指标：
    1. 全局寻优成功率（30 次独立运行中达到预设精度阈值的比例）
    2. 收敛速度（达到精度阈值所需的平均函数评价次数 FEs）
    3. 种群多样性变化曲线（各维度标准差随迭代的衰减）
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ============================ 基准测试函数 ============================
# 每个函数同时提供两个版本：
#   f       —— 单点评价，签名 f(x)->float，便于单点调用与结果复算
#   f_batch —— 批量向量化评价，签名 f(X)->(pop,)，X 形状 (pop, dim)
# 向量化后整代适应度评价由 Python 循环转为一次矩阵运算，实测提速约 13x
def sphere_single(x):
    return float(np.sum(x ** 2))


def sphere_batch(X):
    return np.sum(X ** 2, axis=1)


def rastrigin_single(x):
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def rastrigin_batch(X):
    return 10.0 * X.shape[1] + np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


# 每个函数返回 (函数对象, 维度, 搜索下界, 搜索上界, 理论最优值, 精度阈值)
FUNCS = {
    "Sphere": {
        "f": sphere_single, "f_batch": sphere_batch,
        "dim": 30, "lb": -100.0, "ub": 100.0, "opt": 0.0, "thr": 1e-4,
    },
    "Rastrigin": {
        "f": rastrigin_single, "f_batch": rastrigin_batch,
        "dim": 30, "lb": -5.12, "ub": 5.12, "opt": 0.0, "thr": 50.0,
    },
}

# 两种参数机制的推荐配置
#   w-PSO : c1 = c2 = 2.0，惯性权重 0.9 -> 0.4 线性递减
#   CF-PSO: c1 = c2 = 2.05 => phi = 4.1 > 4，Clerc 收缩因子 chi ≈ 0.7298
#           （注意：若取 c1=c2=2.0，则 phi=4 恰好落在临界点，chi=1.0 退化为非收缩，
#             速度振荡不衰减，收敛性能急剧变差）
MODE_CFG = {
    "w":  {"c1": 2.0,  "c2": 2.0,  "label": "线性递减惯性权重 w-PSO"},
    "cf": {"c1": 2.05, "c2": 2.05, "label": "Clerc 约束系数 CF-PSO"},
}


# ============================ 基本 PSO 框架 ============================
def pso(f, dim, lb, ub, mode="w",
        n_pop=40, max_iter=2000, c1=2.0, c2=2.0,
        w_start=0.9, w_end=0.4, v_max_ratio=0.2,
        thr=1e-4, opt=0.0, seed=None, record_curve=True, f_batch=None):
    """
    粒子群优化算法（统一框架，通过 mode 切换参数机制）
        mode = "w"  : 线性递减惯性权重策略  w: w_start -> w_end
        mode = "cf" : Clerc 约束系数机制    chi = 2/|2-phi-sqrt(phi^2-4phi)|, phi=c1+c2

    f       : 单点评价函数 f(x)->float
    f_batch : 批量向量化评价函数 f(X)->(pop,)，为 None 时退化为逐点循环

    返回：最优解、最优值、函数评价次数、达到阈值所需 FEs、多样性曲线、收敛曲线
    """
    # 统一的整代适应度评价入口：优先走向量化路径
    if f_batch is None:
        def evaluate(P):
            return np.array([f(x) for x in P])
    else:
        evaluate = f_batch

    rng = np.random.default_rng(seed)
    v_max = v_max_ratio * (ub - lb)

    # ---- 1) 初始化种群位置与速度 ----
    X = rng.uniform(lb, ub, size=(n_pop, dim))
    V = rng.uniform(-v_max, v_max, size=(n_pop, dim))

    n_fe = 0
    fit = evaluate(X); n_fe += n_pop

    pbest = X.copy()                       # 个体历史最优位置
    pbest_fit = fit.copy()                 # 个体历史最优适应度
    gi = int(np.argmin(pbest_fit))         # 全局最优索引
    gbest = pbest[gi].copy()
    gbest_fit = float(pbest_fit[gi])

    # ---- 2) Clerc 约束系数 ----
    phi = c1 + c2
    chi = 2.0 / abs(2.0 - phi - np.sqrt(max(phi ** 2 - 4 * phi, 0.0)))

    fe_to_thr = None                       # 首次达到精度阈值的 FEs
    curve = []                             # 每代全局最优适应度
    diversity = []                         # 每代种群各维度平均标准差
    if abs(gbest_fit - opt) < thr:
        fe_to_thr = n_fe

    for it in range(max_iter):
        # ---- 3) 惯性权重：线性递减 或 使用 Clerc 系数 ----
        w = w_start - (w_start - w_end) * it / max(max_iter - 1, 1)

        r1 = rng.random((n_pop, dim))
        r2 = rng.random((n_pop, dim))

        if mode == "w":
            # 标准速度更新方程（惯性项 + 认知项 + 社会项）
            V = (w * V
                 + c1 * r1 * (pbest - X)
                 + c2 * r2 * (gbest - X))
        else:
            # Clerc 约束系数：对速度整体施加收缩因子，天然抑制速度发散
            V = chi * (V
                       + c1 * r1 * (pbest - X)
                       + c2 * r2 * (gbest - X))

        V = np.clip(V, -v_max, v_max)      # 速度限幅
        X = np.clip(X + V, lb, ub)         # 位置更新 + 边界处理

        # ---- 4) 适应度评价与个体/全局最优更新 ----
        fit = evaluate(X); n_fe += n_pop

        better = fit < pbest_fit
        pbest[better] = X[better]
        pbest_fit[better] = fit[better]

        gi = int(np.argmin(pbest_fit))
        if pbest_fit[gi] < gbest_fit:
            gbest_fit = float(pbest_fit[gi])
            gbest = pbest[gi].copy()

        # ---- 5) 记录曲线与统计 ----
        if record_curve:
            curve.append(gbest_fit)
            diversity.append(float(np.mean(np.std(X, axis=0))))

        if fe_to_thr is None and abs(gbest_fit - opt) < thr:
            fe_to_thr = n_fe

    return {
        "x": gbest, "f": gbest_fit, "fes": n_fe,
        "fe_to_thr": fe_to_thr, "curve": np.array(curve),
        "diversity": np.array(diversity),
    }


# ============================ 多次独立运行统计 ============================
def run_multiple(f, dim, lb, ub, mode, thr, opt, n_runs=30, seed0=1000,
                 f_batch=None, **kw):
    """独立运行 n_runs 次，统计成功率 / 均值 / 标准差 / 平均收敛 FEs"""
    finals, fes_list, div_curves, conv_curves = [], [], [], []
    n_success = 0
    cfg = MODE_CFG[mode]
    for r in range(n_runs):
        res = pso(f, dim, lb, ub, mode=mode, thr=thr, opt=opt,
                  c1=cfg["c1"], c2=cfg["c2"], seed=seed0 + r,
                  f_batch=f_batch, **kw)
        finals.append(res["f"])
        div_curves.append(res["diversity"])
        conv_curves.append(res["curve"])
        if res["fe_to_thr"] is not None:
            n_success += 1
            fes_list.append(res["fe_to_thr"])
    finals = np.array(finals)
    return {
        "mean": float(np.mean(finals)),
        "std": float(np.std(finals)),
        "best": float(np.min(finals)),
        "worst": float(np.max(finals)),
        "success_rate": 100.0 * n_success / n_runs,
        "mean_fes": float(np.mean(fes_list)) if fes_list else float("nan"),
        "div_mean": np.mean(np.array(div_curves), axis=0),
        "conv_mean": np.mean(np.array(conv_curves), axis=0),
        "finals": finals,
    }


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 30
    print("=" * 90)
    print("实验二 任务1：连续 PSO 参数机制对比（线性递减惯性权重 w-PSO vs Clerc 约束系数 CF-PSO）")
    print("参数设置：种群规模 40，最大迭代 2000，独立运行 30 次")
    print("          w-PSO : c1=c2=2.0,  w: 0.9 -> 0.4 线性递减")
    print("          CF-PSO: c1=c2=2.05, phi=4.1, chi=2/|2-phi-sqrt(phi^2-4phi)| ≈ 0.7298")
    print("=" * 90)

    all_results = {}
    for fname, cfg in FUNCS.items():
        print(f"\n{'#' * 90}")
        print(f"# 测试函数：{fname}（维度 {cfg['dim']}，"
              f"搜索范围 [{cfg['lb']}, {cfg['ub']}]，精度阈值 {cfg['thr']}）")
        print(f"{'#' * 90}")
        print(f"{'算法机制':<28}{'均值':<16}{'标准差':<16}{'最优':<16}"
              f"{'最差':<16}{'成功率':<12}{'平均FEs':<14}")
        print("-" * 118)

        res_by_mode = {}
        for mode in ("w", "cf"):
            r = run_multiple(cfg["f"], cfg["dim"], cfg["lb"], cfg["ub"],
                             mode, cfg["thr"], cfg["opt"], n_runs=N_RUNS,
                             f_batch=cfg["f_batch"])
            res_by_mode[mode] = r
            print(f"{MODE_CFG[mode]['label']:<28}{r['mean']:<16.6e}{r['std']:<16.6e}"
                  f"{r['best']:<16.6e}{r['worst']:<16.6e}"
                  f"{r['success_rate']:<12.1f}{r['mean_fes']:<14.1f}")
        all_results[fname] = res_by_mode

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(2, 3, figsize=(19, 10))
    colors = {"w": "tab:red", "cf": "tab:blue"}
    labels = {m: MODE_CFG[m]["label"] for m in ("w", "cf")}

    for row, (fname, res_by_mode) in enumerate(all_results.items()):
        # 收敛曲线
        ax = axes[row, 0]
        for mode, r in res_by_mode.items():
            ax.semilogy(np.arange(1, len(r["conv_mean"]) + 1),
                        r["conv_mean"] + 1e-16, color=colors[mode],
                        linewidth=1.8, label=labels[mode])
        ax.set_xlabel("迭代次数"); ax.set_ylabel("全局最优适应度（对数）")
        ax.set_title(f"{fname}：收敛曲线（30 次平均）")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

        # 多样性曲线
        ax = axes[row, 1]
        for mode, r in res_by_mode.items():
            ax.plot(np.arange(1, len(r["div_mean"]) + 1), r["div_mean"],
                    color=colors[mode], linewidth=1.8, label=labels[mode])
        ax.set_xlabel("迭代次数"); ax.set_ylabel("种群平均标准差（多样性）")
        ax.set_title(f"{fname}：种群多样性衰减曲线")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

        # 30 次最终结果箱线图
        ax = axes[row, 2]
        data = [np.log10(res_by_mode[m]["finals"] + 1e-16) for m in ["w", "cf"]]
        bp = ax.boxplot(data, tick_labels=["w-PSO", "CF-PSO"], patch_artist=True,
                        widths=0.5)
        for patch, m in zip(bp["boxes"], ["w", "cf"]):
            patch.set_facecolor(colors[m]); patch.set_alpha(0.55)
        ax.set_ylabel("log10(最终最优适应度)")
        ax.set_title(f"{fname}：30 次独立运行结果分布")
        ax.grid(True, alpha=0.3)

    plt.suptitle("实验二 任务1：PSO 核心参数机制对比", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp2_task1_pso_params.png", dpi=150)
    print("\n[已保存] exp2_task1_pso_params.png")

    # ---------- 单独绘制成功率与收敛速度柱状图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    fnames = list(all_results.keys())
    xpos = np.arange(len(fnames))
    width = 0.36

    for k, mode in enumerate(["w", "cf"]):
        sr = [all_results[fn][mode]["success_rate"] for fn in fnames]
        axes[0].bar(xpos + (k - 0.5) * width, sr, width,
                    color=colors[mode], alpha=0.85, label=labels[mode])
    axes[0].set_xticks(xpos); axes[0].set_xticklabels(fnames)
    axes[0].set_ylabel("全局寻优成功率 (%)"); axes[0].set_ylim(0, 105)
    axes[0].set_title("全局寻优成功率对比（30 次独立运行）")
    axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(fontsize=9)

    for k, mode in enumerate(["w", "cf"]):
        mf = [all_results[fn][mode]["mean_fes"] for fn in fnames]
        axes[1].bar(xpos + (k - 0.5) * width, mf, width,
                    color=colors[mode], alpha=0.85, label=labels[mode])
    axes[1].set_xticks(xpos); axes[1].set_xticklabels(fnames)
    axes[1].set_ylabel("达到精度阈值平均所需 FEs")
    axes[1].set_title("收敛速度对比（平均函数评价次数）")
    axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("exp2_task1_pso_metrics.png", dpi=150)
    print("[已保存] exp2_task1_pso_metrics.png")

    return all_results


if __name__ == "__main__":
    run_experiment()
