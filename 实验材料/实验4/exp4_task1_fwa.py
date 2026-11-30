"""
实验四 任务1：基本烟花算法（Fireworks Algorithm, FWA）核心算子构建与基准函数测试

算法机理（模拟夜空烟花爆炸产生火花群的瞬时涌现搜索）：
    1. 爆炸算子：每个烟花按适应度优劣分配火花数目 s_i 与爆炸幅度 A_i
       —— 适应度越好，火花越多（s_i 大）且爆炸半径越小（A_i 小），
          实现"优者精搜、劣者粗探"的自适应资源分配。
          注意 s_i 与 A_i 的方向相反：s_i ∝ (f_max - f_i)，A_i ∝ (f_i - f_min)
    2. 变异算子：随机选一个烟花，在随机若干维度上施加高斯扰动，
       为种群注入全新基因，防止陷入局部最优。
    3. 映射规则：越界火花用取模映射折回搜索空间，保持种群规模稳定。
    4. 选择策略：精英保留 + 基于"距离"的轮盘赌，
       R(x_i) = Σ_j d(x_i, x_j)，与其它火花距离越远越容易被选中，
       从而维持种群多样性（这是 FWA 区别于其它群智能算法的关键设计）。

核心参数：
    n    烟花个数      m    总火花数      a,b  火花数上下限系数
    A_hat 最大爆炸幅度  mu   高斯变异火花数  z    每代扰动的维度数
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import BENCHMARKS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


# ============================ 映射规则 ============================
def apply_mapping(X, lb, ub):
    """越界映射：用取模运算把越界坐标折回 [lb, ub] 区间内"""
    span = ub - lb
    return lb + np.mod(X - lb, span)


# ============================ 基于距离的选择策略 ============================
def distance_selection(X, fit, n_select, rng, best_idx):
    """
    精英保留 + 距离轮盘赌选择
        R(x_i) = Σ_j ||x_i - x_j||   与其它个体的距离之和
        选择概率 p_i = R(x_i) / Σ R(x_j)
    返回选中的索引数组
    """
    n = len(X)
    selected = [best_idx]                       # 先保留最优个体（精英策略）

    if n_select > 1:
        # 向量化计算两两欧氏距离
        diff = X[:, None, :] - X[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=-1))     # (n, n)
        R = np.sum(dist, axis=1)                       # 到其它个体的距离之和
        R = np.maximum(R, 1e-12)
        prob = R / np.sum(R)

        # 轮盘赌抽取（允许重复，符合原始 FWA 设计）
        idx = rng.choice(n, size=n_select - 1, p=prob)
        selected.extend(idx.tolist())

    return np.array(selected, dtype=int)


# ============================ 基本烟花算法 ============================
def fwa(f_batch, dim, lb, ub, n=5, m=50, a=0.04, b=0.8, A_hat=None,
        mu=5, z_ratio=0.5, max_iter=500, seed=None, record_curve=True):
    """
    基本烟花算法 (FWA)

    参数：
        n        : 烟花个数
        m        : 每次爆炸产生的总火花数
        a, b     : 火花数下限/上限系数（a*m <= s_i <= b*m）
        A_hat    : 最大爆炸幅度（默认取搜索范围的 40%）
        mu       : 高斯变异火花数
        z_ratio  : 每代扰动的维度比例
    返回：最优解、最优值、收敛曲线、函数评价次数、耗时
    """
    rng = np.random.default_rng(seed)
    if A_hat is None:
        A_hat = 0.4 * (ub - lb)
    z = max(1, int(round(dim * z_ratio)))
    eps = 1e-12

    # ---- 1) 初始化烟花种群 ----
    X = rng.uniform(lb, ub, size=(n, dim))
    fit = f_batch(X)
    n_fe = n

    best_x = X[np.argmin(fit)].copy()
    best_f = float(np.min(fit))
    curve, fe_curve = [best_f], [n_fe]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        f_max, f_min = float(np.max(fit)), float(np.min(fit))

        # ---- 2) 爆炸算子：分配火花数与爆炸幅度 ----
        # 适应度越好（f_i 越小）-> 火花数越多；适应度越差 -> 爆炸幅度越大
        s_raw = m * (f_max - fit + eps) / (np.sum(f_max - fit) + n * eps)
        s = np.round(s_raw).astype(int)
        s = np.clip(s, int(np.round(a * m)), int(np.round(b * m)))

        A_raw = A_hat * (fit - f_min + eps) / (np.sum(fit - f_min) + n * eps)
        A = A_raw

        # ---- 3) 生成爆炸火花 ----
        total_sparks = int(np.sum(s))
        # 预生成所有火花所属的烟花索引与扰动维度掩码
        owner = np.repeat(np.arange(n), s)
        offsets = rng.uniform(-1.0, 1.0, size=(total_sparks, dim)) * A[owner][:, None]

        # 每个火花随机选择 z 个维度施加扰动
        mask = np.zeros((total_sparks, dim), dtype=bool)
        for k in range(total_sparks):
            dims = rng.choice(dim, size=z, replace=False)
            mask[k, dims] = True
        sparks_exp = X[owner].copy()
        sparks_exp[mask] += offsets[mask]

        # ---- 4) 高斯变异火花 ----
        if mu > 0:
            owner_mut = rng.integers(0, n, size=mu)
            sparks_mut = X[owner_mut].copy()
            mask_m = np.zeros((mu, dim), dtype=bool)
            for k in range(mu):
                dims = rng.choice(dim, size=z, replace=False)
                mask_m[k, dims] = True
            gauss = rng.normal(1.0, 1.0, size=(mu, dim))       # 乘性高斯扰动
            sparks_mut[mask_m] *= gauss[mask_m]
        else:
            sparks_mut = np.empty((0, dim))

        # ---- 5) 映射规则：越界火花折回搜索空间 ----
        all_sparks = np.vstack([sparks_exp, sparks_mut]) if len(sparks_mut) else sparks_exp
        all_sparks = np.clip(apply_mapping(all_sparks, lb, ub), lb, ub)

        # ---- 6) 合并种群并评价 ----
        cand = np.vstack([X, all_sparks])
        cand_fit = f_batch(cand)
        n_fe += len(cand)

        # ---- 7) 选择下一代烟花 ----
        keep = distance_selection(cand, cand_fit, n, rng, int(np.argmin(cand_fit)))
        X = cand[keep].copy()
        fit = cand_fit[keep]

        if float(np.min(fit)) < best_f:
            best_f = float(np.min(fit))
            best_x = X[np.argmin(fit)].copy()

        if record_curve:
            curve.append(best_f)
            fe_curve.append(n_fe)

    return {
        "x": best_x, "f": best_f,
        "curve": np.array(curve), "fe_curve": np.array(fe_curve),
        "fes": n_fe, "time": time.perf_counter() - t0,
    }


# ============================ 多次独立运行统计 ============================
def run_multiple(f_batch, dim, lb, ub, n_runs=30, seed0=5000, **kw):
    finals, curves, fe_curves, fes_list, times = [], [], [], [], []
    for r in range(n_runs):
        res = fwa(f_batch, dim, lb, ub, seed=seed0 + r, **kw)
        finals.append(res["f"])
        curves.append(res["curve"])
        fe_curves.append(res["fe_curve"])
        fes_list.append(res["fes"])
        times.append(res["time"])
    finals = np.array(finals)
    return {
        "mean": float(np.mean(finals)), "std": float(np.std(finals)),
        "best": float(np.min(finals)), "worst": float(np.max(finals)),
        "median": float(np.median(finals)),
        "curve": np.mean(np.array(curves), axis=0),
        "fe_curve": np.mean(np.array(fe_curves), axis=0),
        "fes": float(np.mean(fes_list)), "time": float(np.mean(times)),
        "all": finals,
    }


# ============================ 实验主流程 ============================
def run_experiment():
    N_RUNS = 30
    FUNCS = ["Sphere", "Rastrigin"]

    print("=" * 100)
    print("实验四 任务1：基本烟花算法（FWA）核心算子构建与基准函数测试")
    print("=" * 100)
    print("参数：烟花数 n=5，总火花数 m=50，a=0.04，b=0.8，"
          "A_hat=0.4*range，高斯火花 mu=5，z=0.5*dim")
    print("      维度 30，迭代 500，独立运行 30 次")
    print("=" * 100)

    print(f"\n{'函数':<12}{'理论最优':<12}{'均值':<16}{'标准差':<16}"
          f"{'最优':<16}{'最差':<16}{'平均耗时(s)':<14}")
    print("-" * 100)

    results = {}
    for fname in FUNCS:
        cfg = BENCHMARKS[fname]
        r = run_multiple(cfg["f_batch"], cfg["dim"], cfg["lb"], cfg["ub"],
                         n_runs=N_RUNS, max_iter=500)
        results[fname] = r
        print(f"{fname:<12}{cfg['opt']:<12.1f}{r['mean']:<16.6e}{r['std']:<16.6e}"
              f"{r['best']:<16.6e}{r['worst']:<16.6e}{r['time']:<14.3f}")

    # ---------- 绘制收敛曲线 ----------
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    colors = {"Sphere": "tab:blue", "Rastrigin": "tab:red"}

    ax = axes[0]
    for fname in FUNCS:
        r = results[fname]
        ax.semilogy(np.arange(len(r["curve"])), r["curve"] + 1e-16,
                    color=colors[fname], linewidth=1.9, label=f"{fname}（30 次平均）")
    ax.set_xlabel("迭代代数"); ax.set_ylabel("最优适应度（对数坐标）")
    ax.set_title("收敛曲线（vs 迭代代数）")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    for fname in FUNCS:
        r = results[fname]
        ax.semilogy(r["fe_curve"], r["curve"] + 1e-16,
                    color=colors[fname], linewidth=1.9, label=fname)
    ax.set_xlabel("累计函数评价次数 FEs"); ax.set_ylabel("最优适应度（对数坐标）")
    ax.set_title("收敛曲线（vs 函数评价次数）")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)

    ax = axes[2]
    bp = ax.boxplot([np.log10(results[f]["all"] + 1e-16) for f in FUNCS],
                    patch_artist=True, widths=0.5, tick_labels=FUNCS)
    for patch, f in zip(bp["boxes"], FUNCS):
        patch.set_facecolor(colors[f]); patch.set_alpha(0.55)
    ax.set_ylabel("log10(最终最优适应度)")
    ax.set_title(f"{N_RUNS} 次独立运行结果分布")
    ax.grid(True, alpha=0.3)

    plt.suptitle("实验四 任务1：基本烟花算法（FWA）基准函数测试", fontsize=15)
    plt.tight_layout()
    plt.savefig("exp4_task1_fwa.png", dpi=150)
    print("\n[已保存] exp4_task1_fwa.png")

    return results


if __name__ == "__main__":
    run_experiment()
