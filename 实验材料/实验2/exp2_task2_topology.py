"""
实验二 任务2：社会拓扑结构对搜索特性的影响
星型全局拓扑 gbest PSO  vs  环型局部拓扑 lbest PSO

针对多模态、易陷入局部极值的函数，对比两种拓扑的寻优行为。
评价指标：
    1. 全局寻优成功率（30 次独立运行）
    2. 收敛速度（达到阈值所需平均 FEs）
    3. 种群多样性衰减速率（抗早熟能力）

拓扑说明：
    - 星型 (Star / gbest)：所有粒子共享唯一全局最优 gbest，信息瞬时全连通传播，
      收敛快但极易早熟。
    - 环型 (Ring / lbest)：粒子按索引排成环，每个粒子 i 只与 i±1, ..., i±k 相连，
      邻域规模 2k+1（本实验取 k=2，即邻域规模 5）。信息传播慢，
      但多个子群并行搜索，能长期保持多样性，抗早熟能力强。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ============================ 多模态基准函数 ============================
# 每个函数提供单点版 f 与批量向量化版 f_batch（X 形状 (pop, dim) -> (pop,)）
def rastrigin_single(x):
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def rastrigin_batch(X):
    return 10.0 * X.shape[1] + np.sum(X ** 2 - 10.0 * np.cos(2.0 * np.pi * X), axis=1)


def ackley_single(x):
    return float(-20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
                 - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e)


def ackley_batch(X):
    t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(X ** 2, axis=1)))
    t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * X), axis=1))
    return t1 + t2 + 20.0 + np.e


def griewank_single(x):
    return float(np.sum(x ** 2) / 4000.0
                 - np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1)))) + 1.0)


def griewank_batch(X):
    dim = X.shape[1]
    scale = np.sqrt(np.arange(1, dim + 1))
    return (np.sum(X ** 2, axis=1) / 4000.0
            - np.prod(np.cos(X / scale), axis=1) + 1.0)


FUNCS = {
    "Rastrigin": {
        "f": rastrigin_single, "f_batch": rastrigin_batch,
        "dim": 30, "lb": -5.12, "ub": 5.12, "opt": 0.0, "thr": 40.0,
    },
    "Ackley": {
        "f": ackley_single, "f_batch": ackley_batch,
        "dim": 30, "lb": -32.768, "ub": 32.768, "opt": 0.0, "thr": 1e-2,
    },
    "Griewank": {
        "f": griewank_single, "f_batch": griewank_batch,
        "dim": 30, "lb": -600.0, "ub": 600.0, "opt": 0.0, "thr": 1e-2,
    },
}


# ============================ 邻域构建 ============================
def build_ring_neighbors(n_pop, k):
    """环型拓扑：粒子 i 的邻域索引为 i-k, ..., i-1, i, i+1, ..., i+k（模 n_pop）"""
    idx = np.arange(n_pop)
    return np.array([[(i + d) % n_pop for d in range(-k, k + 1)] for i in idx])


# ============================ 带拓扑的 PSO ============================
def pso_topology(f, dim, lb, ub, topology="gbest", k=2,
                 n_pop=40, max_iter=3000, c1=2.0, c2=2.0,
                 w_start=0.9, w_end=0.4, v_max_ratio=0.2,
                 thr=1e-2, opt=0.0, seed=None, f_batch=None):
    """
    通用拓扑 PSO
        topology = "gbest" : 星型全连通，社会项使用全局最优
        topology = "lbest" : 环型局部邻域，社会项使用邻域最优
    f       : 单点评价函数；f_batch : 批量向量化评价函数（为 None 时退化为逐点循环）
    """
    # 统一的整代适应度评价入口
    if f_batch is None:
        def evaluate(P):
            return np.array([f(x) for x in P])
    else:
        evaluate = f_batch

    rng = np.random.default_rng(seed)
    v_max = v_max_ratio * (ub - lb)

    X = rng.uniform(lb, ub, size=(n_pop, dim))
    V = rng.uniform(-v_max, v_max, size=(n_pop, dim))

    n_fe = 0
    fit = evaluate(X); n_fe += n_pop

    pbest = X.copy()
    pbest_fit = fit.copy()

    neighbors = build_ring_neighbors(n_pop, k) if topology == "lbest" else None

    def get_social_target():
        """返回每个粒子的社会学习目标位置"""
        if topology == "gbest":
            gi = int(np.argmin(pbest_fit))
            return np.tile(pbest[gi], (n_pop, 1)), float(pbest_fit[gi])
        else:
            # 邻域最优：对每个粒子在其邻域内找适应度最小的个体
            nb_fit = pbest_fit[neighbors]                    # (n_pop, 2k+1)
            best_local = np.argmin(nb_fit, axis=1)           # (n_pop,)
            idx = neighbors[np.arange(n_pop), best_local]
            return pbest[idx], float(np.min(pbest_fit))

    social, gbest_fit = get_social_target()
    fe_to_thr = n_fe if abs(gbest_fit - opt) < thr else None

    curve, diversity = [], []

    for it in range(max_iter):
        w = w_start - (w_start - w_end) * it / max(max_iter - 1, 1)
        r1 = rng.random((n_pop, dim))
        r2 = rng.random((n_pop, dim))

        # 速度更新：认知项使用自身 pbest，社会项使用拓扑定义的"社会目标"
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (social - X)
        V = np.clip(V, -v_max, v_max)
        X = np.clip(X + V, lb, ub)

        fit = evaluate(X); n_fe += n_pop
        better = fit < pbest_fit
        pbest[better] = X[better]
        pbest_fit[better] = fit[better]

        social, gbest_fit = get_social_target()

        curve.append(gbest_fit)
        diversity.append(float(np.mean(np.std(X, axis=0))))

        if fe_to_thr is None and abs(gbest_fit - opt) < thr:
            fe_to_thr = n_fe

    gi = int(np.argmin(pbest_fit))
    return {
        "x": pbest[gi], "f": float(pbest_fit[gi]), "fes": n_fe,
        "fe_to_thr": fe_to_thr, "curve": np.array(curve),
        "diversity": np.array(diversity),
    }


# ============================ 多次运行统计 ============================
def run_multiple(f, dim, lb, ub, topology, thr, opt, n_runs=30, seed0=2000,
                 f_batch=None, **kw):
    finals, fes_list, div_curves, conv_curves = [], [], [], []
    n_success = 0
    for r in range(n_runs):
        res = pso_topology(f, dim, lb, ub, topology=topology, thr=thr,
                           opt=opt, seed=seed0 + r, f_batch=f_batch, **kw)
        finals.append(res["f"])
        div_curves.append(res["diversity"])
        conv_curves.append(res["curve"])
        if res["fe_to_thr"] is not None:
            n_success += 1
            fes_list.append(res["fe_to_thr"])
    finals = np.array(finals)
    return {
        "mean": float(np.mean(finals)), "std": float(np.std(finals)),
        "best": float(np.min(finals)), "worst": float(np.max(finals)),
        "success_rate": 100.0 * n_success / n_runs,
        "mean_fes": float(np.mean(fes_list)) if fes_list else float("nan"),
        "div_mean": np.mean(np.array(div_curves), axis=0),
        "conv_mean": np.mean(np.array(conv_curves), axis=0),
        "finals": finals,
    }


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 30
    print("=" * 100)
    print("实验二 任务2：社会拓扑结构对搜索特性的影响（星型 gbest PSO vs 环型 lbest PSO）")
    print("参数设置：种群规模 40，最大迭代 3000，c1=c2=2.0，w: 0.9->0.4")
    print("          环型拓扑邻域参数 k=2（每个粒子连接左右各 2 个邻居，邻域规模 5）")
    print("=" * 100)

    TOPO = {"gbest": "星型全局拓扑 gbest PSO", "lbest": "环型局部拓扑 lbest PSO"}
    all_results = {}

    for fname, cfg in FUNCS.items():
        print(f"\n{'#' * 100}")
        print(f"# 测试函数：{fname}（维度 {cfg['dim']}，精度阈值 {cfg['thr']}）")
        print(f"{'#' * 100}")
        print(f"{'拓扑结构':<30}{'均值':<16}{'标准差':<16}{'最优':<16}"
              f"{'最差':<16}{'成功率':<12}{'平均FEs':<14}")
        print("-" * 124)

        res_by_topo = {}
        for topo in ("gbest", "lbest"):
            r = run_multiple(cfg["f"], cfg["dim"], cfg["lb"], cfg["ub"],
                             topo, cfg["thr"], cfg["opt"], n_runs=N_RUNS,
                             f_batch=cfg["f_batch"])
            res_by_topo[topo] = r
            print(f"{TOPO[topo]:<30}{r['mean']:<16.6e}{r['std']:<16.6e}"
                  f"{r['best']:<16.6e}{r['worst']:<16.6e}"
                  f"{r['success_rate']:<12.1f}{r['mean_fes']:<14.1f}")
        all_results[fname] = res_by_topo

    # ---------- 绘图 ----------
    colors = {"gbest": "tab:red", "lbest": "tab:green"}
    n_f = len(all_results)

    fig, axes = plt.subplots(n_f, 3, figsize=(19, 5 * n_f))
    if n_f == 1:
        axes = axes.reshape(1, -1)

    for row, (fname, res_by_topo) in enumerate(all_results.items()):
        ax = axes[row, 0]
        for topo, r in res_by_topo.items():
            ax.semilogy(np.arange(1, len(r["conv_mean"]) + 1),
                        r["conv_mean"] + 1e-16, color=colors[topo],
                        linewidth=1.8, label=TOPO[topo])
        ax.set_xlabel("迭代次数"); ax.set_ylabel("全局最优适应度（对数）")
        ax.set_title(f"{fname}：收敛曲线（30 次平均）")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

        ax = axes[row, 1]
        for topo, r in res_by_topo.items():
            ax.plot(np.arange(1, len(r["div_mean"]) + 1), r["div_mean"],
                    color=colors[topo], linewidth=1.8, label=TOPO[topo])
        ax.set_xlabel("迭代次数"); ax.set_ylabel("种群平均标准差（多样性）")
        ax.set_title(f"{fname}：种群多样性衰减曲线（抗早熟能力）")
        ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

        ax = axes[row, 2]
        data = [np.log10(res_by_topo[t]["finals"] + 1e-16) for t in ("gbest", "lbest")]
        bp = ax.boxplot(data, tick_labels=["gbest\n(星型)", "lbest\n(环型)"],
                        patch_artist=True, widths=0.5)
        for patch, t in zip(bp["boxes"], ("gbest", "lbest")):
            patch.set_facecolor(colors[t]); patch.set_alpha(0.55)
        ax.set_ylabel("log10(最终最优适应度)")
        ax.set_title(f"{fname}：30 次独立运行结果分布")
        ax.grid(True, alpha=0.3)

    plt.suptitle("实验二 任务2：社会拓扑结构对 PSO 搜索特性的影响", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp2_task2_topology.png", dpi=150)
    print("\n[已保存] exp2_task2_topology.png")

    # ---------- 指标汇总柱状图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    fnames = list(all_results.keys())
    xpos = np.arange(len(fnames))
    width = 0.36

    for k2, topo in enumerate(("gbest", "lbest")):
        sr = [all_results[fn][topo]["success_rate"] for fn in fnames]
        axes[0].bar(xpos + (k2 - 0.5) * width, sr, width,
                    color=colors[topo], alpha=0.85, label=TOPO[topo])
    axes[0].set_xticks(xpos); axes[0].set_xticklabels(fnames)
    axes[0].set_ylabel("全局寻优成功率 (%)"); axes[0].set_ylim(0, 105)
    axes[0].set_title("全局寻优成功率对比"); axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=9)

    for k2, topo in enumerate(("gbest", "lbest")):
        mf = [all_results[fn][topo]["mean_fes"] for fn in fnames]
        axes[1].bar(xpos + (k2 - 0.5) * width, mf, width,
                    color=colors[topo], alpha=0.85, label=TOPO[topo])
    axes[1].set_xticks(xpos); axes[1].set_xticklabels(fnames)
    axes[1].set_ylabel("达到阈值平均 FEs")
    axes[1].set_title("收敛速度对比"); axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=9)

    # 多样性衰减速率：后期（最后 20%）多样性 / 初期多样性
    decay = {}
    for topo in ("gbest", "lbest"):
        vals = []
        for fn in fnames:
            d = all_results[fn][topo]["div_mean"]
            n = len(d)
            early = np.mean(d[:max(n // 20, 1)])
            late = np.mean(d[int(n * 0.8):])
            vals.append(late / early if early > 0 else 0.0)
        decay[topo] = vals
    for k2, topo in enumerate(("gbest", "lbest")):
        axes[2].bar(xpos + (k2 - 0.5) * width, decay[topo], width,
                    color=colors[topo], alpha=0.85, label=TOPO[topo])
    axes[2].set_xticks(xpos); axes[2].set_xticklabels(fnames)
    axes[2].set_ylabel("末期多样性 / 初期多样性")
    axes[2].set_title("多样性衰减速率（越小越易早熟）")
    axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig("exp2_task2_topology_metrics.png", dpi=150)
    print("[已保存] exp2_task2_topology_metrics.png")

    return all_results


if __name__ == "__main__":
    run_experiment()
