"""
实验三 任务3：混合蚁群优化算法 —— 引入 2-opt 局部搜索算子

设计思路：
    纯 ACO 依靠信息素的正反馈逐步改进解，收敛较慢；而在蚁群构建完一条完整
    候选回路后，嵌入经典的 2-opt 边交换局部搜索算子，可以立即消除回路中的
    自相交路径，把解"拉"到当前邻域的最优，再由信息素机制在更好的解空间上
    继续引导搜索。这就是"全局搜索 + 局部搜索"的混合优化范式。

    2-opt 算子：对回路中任意两条不相邻边 (t_i, t_{i+1}) 与 (t_j, t_{j+1})，
    若交换为 (t_i, t_j) 与 (t_{i+1}, t_{j+1}) 后总长度下降，则反转 i+1..j 段。
        增益 delta = D[t_i,t_j] + D[t_{i+1},t_{j+1}] - D[t_i,t_{i+1}] - D[t_j,t_{j+1}]

评价指标：
    1. 回路总长度（最优值 / 平均值）与相对误差率 PDV
    2. 计算效率：达到相同解质量所需的时间与函数评价次数
    3. 相同迭代预算下的解质量差距
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tsp_common import (EIL51_COORDS, EIL51_OPT, distance_matrix,
                        construct_tours, prepare_pheromone, tour_to_xy,
                        tour_length, two_opt)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 混合蚁群算法（可选嵌入 2-opt） ============================
def aco(D, n_ants=30, n_iter=200, alpha=1.0, beta=2.0, rho=0.5, Q=100.0,
        use_2opt=False, two_opt_max_pass=50, seed=None):
    """
    蚁群算法（Ant-Cycle 信息素模型），可选择性嵌入 2-opt 局部搜索

    参数：
        use_2opt          : 是否在每只蚂蚁构造完回路后执行 2-opt
        two_opt_max_pass  : 2-opt 的最大扫描轮数
    返回：
        最优回路、长度、逐代最优长度、逐代累计耗时、逐代累计 FEs
    """
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    tau, tau_a, eta_b = prepare_pheromone(D, alpha, beta)

    best_tour, best_len = None, np.inf
    hist_best, hist_time, hist_fes = [], [], []
    n_fe = 0
    t0 = time.perf_counter()

    for _ in range(n_iter):
        tours = construct_tours(tau_a, eta_b, rng, n_ants, n)
        n_fe += n_ants * n

        # ---- 局部搜索增强：对每条候选回路执行 2-opt ----
        if use_2opt:
            tours = np.array([two_opt(t, D, max_pass=two_opt_max_pass)[0]
                              for t in tours])

        nxt_all = np.roll(tours, -1, axis=1)
        lens = np.sum(D[tours, nxt_all], axis=1)

        k = int(np.argmin(lens))
        if lens[k] < best_len - 1e-10:
            best_len, best_tour = float(lens[k]), tours[k].copy()

        # ---- 信息素挥发与沉积（Ant-Cycle） ----
        tau *= (1.0 - rho)
        dtau = (Q / lens)[:, None]
        np.add.at(tau, (tours, nxt_all), np.broadcast_to(dtau, tours.shape))
        tau = np.maximum(tau, 1e-12)
        np.fill_diagonal(tau, 0.0)
        tau_a = tau ** alpha

        hist_best.append(best_len)
        hist_time.append(time.perf_counter() - t0)
        hist_fes.append(n_fe)

    return {
        "tour": best_tour, "length": best_len,
        "hist_best": np.array(hist_best),
        "hist_time": np.array(hist_time),
        "hist_fes": np.array(hist_fes),
        "time": time.perf_counter() - t0, "fes": n_fe,
    }


# ============================ 由收敛轨迹计算"达到目标质量"的指标 ============================
def metrics_to_target(hist_best, hist_time, hist_fes, targets):
    """对每个目标质量，返回首次达到该质量所需的时间与 FEs（未达到则为 nan）"""
    out = {}
    for tg in targets:
        hit = np.where(hist_best <= tg + 1e-9)[0]
        if len(hit):
            idx = int(hit[0])
            out[tg] = (float(hist_time[idx]), float(hist_fes[idx]))
        else:
            out[tg] = (float("nan"), float("nan"))
    return out


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 10
    N_ITER = 200
    D = distance_matrix(EIL51_COORDS, rounded=True)
    L_opt = EIL51_OPT

    LABEL = {False: "纯 ACO（无局部搜索）", True: "混合 ACO + 2-opt"}
    SHORT = {False: "纯 ACO", True: "ACO\n+ 2-opt"}
    COLOR = {False: "tab:blue", True: "tab:red"}

    print("=" * 100)
    print("实验三 任务3：混合蚁群优化算法 —— 引入 2-opt 局部搜索算子")
    print("=" * 100)
    print("TSP 算例：eil51（TSPLIB 标准算例，已知最优 = 426）")
    print(f"参数：蚂蚁数 30，迭代 {N_ITER}，alpha=1.0，beta=2.0，rho=0.5，Q=100")
    print(f"独立运行次数：{N_RUNS}\n")

    # ---------- 主对比 ----------
    print("-" * 100)
    print(f"{'算法':<30}{'最优':<10}{'平均':<12}{'标准差':<10}"
          f"{'PDV(%)':<10}{'平均耗时(s)':<14}{'FEs':<10}")
    print("-" * 100)

    results = {}
    for u in (False, True):
        lens, curves, times, fes_list = [], [], [], []
        eff_records = []                      # 每次运行的 (hist_time, hist_best)
        for r in range(N_RUNS):
            res = aco(D, n_iter=N_ITER, use_2opt=u, seed=900 + r)
            lens.append(res["length"])
            curves.append(res["hist_best"])
            times.append(res["time"])
            fes_list.append(res["fes"])
            eff_records.append((res["hist_time"], res["hist_best"],
                                res["hist_fes"]))
        lens = np.array(lens)
        results[u] = {
            "best": float(lens.min()), "mean": float(lens.mean()),
            "std": float(lens.std()),
            "pdv": 100.0 * (lens.min() - L_opt) / L_opt,
            "pdv_mean": 100.0 * (lens.mean() - L_opt) / L_opt,
            "time": float(np.mean(times)),
            "curve": np.mean(np.array(curves), axis=0),
            "curve_std": np.std(np.array(curves), axis=0),
            "all": lens,
            "fes": float(np.mean(fes_list)),
            "eff": eff_records,
        }
        r_ = results[u]
        print(f"{LABEL[u]:<30}{r_['best']:<10.0f}{r_['mean']:<12.2f}{r_['std']:<10.2f}"
              f"{r_['pdv']:<10.2f}{r_['time']:<14.3f}{r_['fes']:<10.0f}")

    # ---------- 达到相同解质量所需的时间与 FEs ----------
    # 逐次运行统计"首次达到目标质量"的时刻，对成功运行取平均并给出成功率
    print("\n" + "-" * 112)
    print("【计算效率】达到相同解质量所需的时间与函数评价次数")
    print("            （对每次运行单独判定，成功者取平均；成功率 = 达成该质量的运行占比）")
    print("-" * 112)
    targets = [470, 460, 450, 445, 440, 435, 430, 426]
    print(f"{'目标长度':<10}{'纯ACO成功率':<14}{'纯ACO时间(s)':<16}{'纯ACO FEs':<14}"
          f"{'+2opt成功率':<15}{'+2opt时间(s)':<16}{'+2opt FEs':<14}{'加速比'}")
    print("-" * 112)

    eff_summary = {}
    for tg in targets:
        row = {}
        for u in (False, True):
            ts, fes = [], []
            for ht, hb, hf in results[u]["eff"]:
                hit = np.where(hb <= tg + 1e-9)[0]
                if len(hit):
                    ts.append(ht[hit[0]])
                    fes.append(hf[hit[0]])
            row[u] = {
                "rate": 100.0 * len(ts) / N_RUNS,
                "time": float(np.mean(ts)) if ts else float("nan"),
                "fes": float(np.mean(fes)) if fes else float("nan"),
            }
        eff_summary[tg] = row
        a, b = row[False], row[True]
        speed = (a["time"] / b["time"]) if (np.isfinite(a["time"])
                                            and np.isfinite(b["time"])
                                            and b["time"] > 0) else float("nan")
        fmt = lambda v: f"{v:.3f}" if np.isfinite(v) else "—"
        print(f"{tg:<10}{a['rate']:<14.0f}{fmt(a['time']):<16}{fmt(a['fes']):<14}"
              f"{b['rate']:<15.0f}{fmt(b['time']):<16}{fmt(b['fes']):<14}"
              f"{f'{speed:.2f}x' if np.isfinite(speed) else '—'}")

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(1, 4, figsize=(23, 5.4))

    # (1) 收敛曲线 vs 迭代
    ax = axes[0]
    for u in (False, True):
        ax.plot(np.arange(1, len(results[u]["curve"]) + 1), results[u]["curve"],
                color=COLOR[u], linewidth=1.9, label=LABEL[u])
    ax.axhline(L_opt, color="k", linestyle="--", linewidth=1.5,
               label=f"已知最优 = {L_opt:.0f}")
    ax.set_xlabel("迭代代数"); ax.set_ylabel("当前最优回路长度")
    ax.set_title("收敛曲线 vs 迭代代数")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # (2) 收敛曲线 vs 时间（体现计算效率）
    ax = axes[1]
    for u in (False, True):
        ht = np.mean([e[0] for e in results[u]["eff"]], axis=0)
        hb = results[u]["curve"]
        ax.plot(ht, hb, color=COLOR[u], linewidth=1.9, label=LABEL[u])
    ax.axhline(L_opt, color="k", linestyle="--", linewidth=1.5, label="已知最优")
    ax.set_xlabel("累计运行时间 (s)"); ax.set_ylabel("当前最优回路长度")
    ax.set_title("收敛曲线 vs 运行时间")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # (3) 结果分布
    ax = axes[2]
    bp = ax.boxplot([results[u]["all"] for u in (False, True)],
                    patch_artist=True, widths=0.5,
                    tick_labels=[SHORT[False], SHORT[True]])
    for patch, u in zip(bp["boxes"], (False, True)):
        patch.set_facecolor(COLOR[u]); patch.set_alpha(0.55)
    ax.axhline(L_opt, color="k", linestyle="--", linewidth=1.5, label="已知最优")
    ax.set_ylabel("最终回路长度")
    ax.set_title(f"{N_RUNS} 次独立运行结果分布")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

    # (4) 时间加速比
    ax = axes[3]
    cmp_tg = [tg for tg in targets
              if np.isfinite(eff_summary[tg][False]["time"])
              and np.isfinite(eff_summary[tg][True]["time"])]
    if cmp_tg:
        speeds = [eff_summary[tg][False]["time"] / eff_summary[tg][True]["time"]
                  for tg in cmp_tg]
        ax.bar(range(len(cmp_tg)), speeds, color="tab:green", alpha=0.85, width=0.55)
        ax.axhline(1.0, color="k", linestyle=":", linewidth=1.5)
        ax.set_xticks(range(len(cmp_tg)))
        ax.set_xticklabels([str(t) for t in cmp_tg])
        ax.set_xlabel("目标回路长度"); ax.set_ylabel("时间加速比（纯ACO / ACO+2opt）")
        for x, v in zip(range(len(cmp_tg)), speeds):
            ax.text(x, v, f"{v:.1f}x", ha="center", va="bottom", fontsize=9)
    ax.set_title("达到相同解质量的时间加速比")
    ax.grid(True, axis="y", alpha=0.3)

    plt.suptitle("实验三 任务3：混合蚁群优化算法（ACO + 2-opt）性能对比", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp3_task3_aco_2opt.png", dpi=150)
    print("\n[已保存] exp3_task3_aco_2opt.png")

    # ---------- 最优回路可视化 ----------
    reps = {u: aco(D, n_iter=N_ITER, use_2opt=u, seed=900) for u in (False, True)}
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, u in zip(axes, (False, True)):
        r_ = reps[u]
        xy = tour_to_xy(r_["tour"], EIL51_COORDS)
        ax.plot(xy[:, 0], xy[:, 1], "b.-", linewidth=1.4, markersize=7)
        ax.plot(EIL51_COORDS[0, 0], EIL51_COORDS[0, 1], "r*", markersize=16)
        ax.set_title(f"{LABEL[u]}\n长度 = {r_['length']:.0f}，"
                     f"PDV = {100 * (r_['length'] - L_opt) / L_opt:.2f}%，"
                     f"耗时 {r_['time']:.2f}s")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(True, alpha=0.3)
    plt.suptitle("2-opt 局部搜索对最优回路几何形态的影响", fontsize=14)
    plt.tight_layout()
    plt.savefig("exp3_task3_tours.png", dpi=150)
    print("[已保存] exp3_task3_tours.png")

    return results, eff_summary


if __name__ == "__main__":
    run_experiment()
