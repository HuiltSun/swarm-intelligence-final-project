"""
实验三 任务1：经典蚂蚁系统（Ant System）求解 TSP 及其信息素更新模型对比

对比两种信息素更新模型：
    - Ant-Cycle   :  Δτ_ij = Q / L_k   仅当蚂蚁 k 在本次周游中经过边 (i,j)
                     —— 使用全局路径信息，长路径贡献小，引导性强
    - Ant-Density :  Δτ_ij = Q          仅当蚂蚁 k 经过边 (i,j)
                     —— 不区分路径优劣，所有经过的边获得相同增量（局部/均匀信息）

评价指标：
    1. 回路总长度（最优值 / 平均值）
    2. 相对误差率 PDV = (L_exp - L_opt) / L_opt * 100%
    3. 收敛代数与时间开销
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsp_common import (EIL51_COORDS, EIL51_OPT, distance_matrix,
                        construct_tours, prepare_pheromone, tour_to_xy)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 蚂蚁系统（Ant System） ============================
def ant_system(D, n_ants=30, n_iter=200, alpha=1.0, beta=2.0, rho=0.5,
               Q=100.0, model="cycle", tau0=None, seed=None):
    """
    Ant System 求解 TSP
    参数：
        alpha : 信息素重要程度
        beta  : 启发式（距离倒数）重要程度
        rho   : 信息素挥发率
        Q     : 信息素强度常数
        model : "cycle"   -> Ant-Cycle 模型  Δτ = Q / L_k
                "density" -> Ant-Density 模型 Δτ = Q
                "quantity"-> Ant-Quantity 模型 Δτ = Q / d_ij
    """
    rng = np.random.default_rng(seed)
    n = D.shape[0]

    # 信息素与启发式信息初始化；幂次只依赖常量参数，预先算好避免每代重复计算
    tau, tau_a, eta_b = prepare_pheromone(D, alpha, beta, tau0)

    best_tour, best_len = None, np.inf
    hist_best, hist_mean = [], []
    t0 = time.perf_counter()

    for it in range(n_iter):
        # ---- 1) 批量构造回路 ----
        tours = construct_tours(tau_a, eta_b, rng, n_ants, n)
        nxt_all = np.roll(tours, -1, axis=1)                 # 每条回路的后继城市
        lens = np.sum(D[tours, nxt_all], axis=1)             # (n_ants,) 回路长度

        k = int(np.argmin(lens))
        if lens[k] < best_len:
            best_len = float(lens[k])
            best_tour = tours[k].copy()

        # ---- 2) 信息素挥发 ----
        tau *= (1.0 - rho)

        # ---- 3) 信息素沉积（三种模型，均用 np.add.at 正确处理重复边） ----
        if model == "cycle":
            # Ant-Cycle：全局信息，按回路长度加权
            dtau = (Q / lens)[:, None]
            np.add.at(tau, (tours, nxt_all), np.broadcast_to(dtau, tours.shape))
        elif model == "density":
            # Ant-Density：局部/均匀信息，只要经过就加相同量，与路径质量无关
            np.add.at(tau, (tours, nxt_all), Q)
        elif model == "quantity":
            # Ant-Quantity：局部信息，按边距离加权
            np.add.at(tau, (tours, nxt_all),
                      Q / np.maximum(D[tours, nxt_all], 1e-12))
        else:
            raise ValueError(f"未知模型: {model}")

        # 信息素下限保护，避免某条边信息素归零后永远无法被选中
        tau = np.maximum(tau, 1e-12)
        np.fill_diagonal(tau, 0.0)
        tau_a = tau ** alpha                                 # 同步刷新幂次缓存

        hist_best.append(best_len)
        hist_mean.append(float(np.mean(lens)))

    elapsed = time.perf_counter() - t0
    return {
        "tour": best_tour, "length": best_len,
        "hist_best": np.array(hist_best), "hist_mean": np.array(hist_mean),
        "time": elapsed, "fes": n_ants * n_iter,
    }


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 10
    coords = EIL51_COORDS
    D = distance_matrix(coords, rounded=True)     # TSPLIB EUC_2D 取整距离
    L_opt = EIL51_OPT                             # 已知全局最优 = 426

    print("=" * 96)
    print("实验三 任务1：经典蚂蚁系统（Ant System）求解 TSP 及信息素更新模型对比")
    print("=" * 96)
    print("TSP 算例：eil51（TSPLIB 标准算例，51 城市，对称欧氏距离，EUC_2D 取整）")
    print(f"已知全局最优回路长度 = {L_opt:.0f}")
    print(f"AS 参数：蚂蚁数 30，迭代 200，alpha=1.0，beta=2.0，rho=0.5，Q=100")
    print(f"独立运行次数：{N_RUNS}\n")

    MODELS = {"cycle": "Ant-Cycle（全局信息 Q/L_k）",
              "density": "Ant-Density（局部信息 Q）",
              "quantity": "Ant-Quantity（局部信息 Q/d_ij）"}

    print("-" * 96)
    print(f"{'信息素模型':<34}{'最优长度':<12}{'平均长度':<12}{'标准差':<10}"
          f"{'PDV(%)':<12}{'平均耗时(s)':<14}")
    print("-" * 96)

    results = {}
    for model, label in MODELS.items():
        lengths, times, hists = [], [], []
        for r in range(N_RUNS):
            res = ant_system(D, model=model, seed=100 + r)
            lengths.append(res["length"])
            times.append(res["time"])
            hists.append(res["hist_best"])
        lengths = np.array(lengths)
        results[model] = {
            "best": float(np.min(lengths)),
            "mean": float(np.mean(lengths)),
            "std": float(np.std(lengths)),
            "pdv": 100.0 * (np.min(lengths) - L_opt) / L_opt,
            "pdv_mean": 100.0 * (np.mean(lengths) - L_opt) / L_opt,
            "time": float(np.mean(times)),
            "hist": np.mean(np.array(hists), axis=0),
            "all": lengths,
            "tour": ant_system(D, model=model, seed=100)["tour"],
        }
        r_ = results[model]
        print(f"{label:<34}{r_['best']:<12.0f}{r_['mean']:<12.2f}{r_['std']:<10.2f}"
              f"{r_['pdv']:<12.4f}{r_['time']:<14.3f}")

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    colors = {"cycle": "tab:blue", "density": "tab:orange", "quantity": "tab:green"}

    ax = axes[0]
    for model, r_ in results.items():
        ax.plot(np.arange(1, len(r_["hist"]) + 1), r_["hist"],
                color=colors[model], linewidth=1.8, label=MODELS[model])
    ax.axhline(L_opt, color="k", linestyle="--", linewidth=1.5,
               label=f"参考最优 = {L_opt:.2f}")
    ax.set_xlabel("迭代代数"); ax.set_ylabel("当前最优回路长度")
    ax.set_title("收敛曲线对比（10 次平均）")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    ax = axes[1]
    data = [results[m]["all"] for m in MODELS]
    bp = ax.boxplot(data, tick_labels=["Ant-Cycle", "Ant-Density", "Ant-Quantity"],
                    patch_artist=True, widths=0.55)
    for patch, m in zip(bp["boxes"], MODELS):
        patch.set_facecolor(colors[m]); patch.set_alpha(0.55)
    ax.axhline(L_opt, color="k", linestyle="--", linewidth=1.5, label="参考最优")
    ax.set_ylabel("最终回路长度")
    ax.set_title(f"{N_RUNS} 次独立运行结果分布")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    ax = axes[2]
    ax.bar(range(len(MODELS)), [results[m]["pdv"] for m in MODELS],
           color=[colors[m] for m in MODELS], alpha=0.85, width=0.55)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(["Ant-Cycle", "Ant-Density", "Ant-Quantity"])
    ax.set_ylabel("相对误差率 PDV (%)")
    ax.set_title("相对误差率对比（越小越好）")
    ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("实验三 任务1：蚂蚁系统信息素更新模型对比", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp3_task1_as_models.png", dpi=150)
    print("\n[已保存] exp3_task1_as_models.png")

    # ---------- 最优回路可视化 ----------
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, model in zip(axes, MODELS):
        xy = tour_to_xy(results[model]["tour"], coords)
        ax.plot(xy[:, 0], xy[:, 1], "b.-", linewidth=1.4, markersize=7)
        ax.plot(coords[0, 0], coords[0, 1], "r*", markersize=16)
        ax.set_title(f"{MODELS[model]}\n长度 = {results[model]['best']:.2f}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)
    plt.suptitle("三种信息素模型得到的最优回路", fontsize=14)
    plt.tight_layout()
    plt.savefig("exp3_task1_as_tours.png", dpi=150)
    print("[已保存] exp3_task1_as_tours.png")

    return results


if __name__ == "__main__":
    run_experiment()
