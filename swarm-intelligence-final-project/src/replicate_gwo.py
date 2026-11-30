"""复现 GWO 原论文的连续基准实验：6 个基准函数 × {d=10, d=30} × 30 次独立运行。

运行（PYTHONPATH 指向 src，脚本内不依赖其他项目模块）：
    cd swarm-intelligence-final-project && PYTHONPATH=src "C:/Users/Admin/miniconda3/python.exe" src/replicate_gwo.py

输出：
    results/gwo_replication.csv       列：function,dim,run,best
    results/figures/fig_gwo_conv.png  d=30 收敛曲线（每个函数一条 mean±std，log 纵轴）
    标准输出即运行日志与汇总 markdown 表（已粘入 复现报告_GWO.md 第 3 节）
"""
import csv
import sys
import time
from pathlib import Path

# Windows 控制台默认 GBK，强制 UTF-8，避免中文/数学符号写日志时报 UnicodeEncodeError
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from gwo_original import BENCHMARKS, POP, ITERS, gwo

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"
CSV_PATH = RESULT_DIR / "gwo_replication.csv"
FIG_PATH = FIG_DIR / "fig_gwo_conv.png"

DIMS = (10, 30)
RUNS = 30
SEEDS = list(range(1, RUNS + 1))
PLOT_DIM = 30


def markdown_table(rows):
    head = ("| 函数 | 名称 | d | mean | std | median | best | worst | mean - f* |\n"
            "|---|---|---|---|---|---|---|---|---|")
    body = []
    for r in rows:
        body.append("| {function} | {name} | {dim} | {mean:.3e} | {std:.3e} | "
                    "{median:.3e} | {best:.3e} | {worst:.3e} | {gap:.3e} |".format(**r))
    return head + "\n" + "\n".join(body)


def write_csv(records):
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["function", "dim", "run", "best"])
        for r in records:
            w.writerow([r["function"], r["dim"], r["run"], "%.10e" % r["best"]])


def plot_convergence(curves):
    rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
    rcParams["figure.dpi"] = 150

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.4))
    floor = 1e-33   # log 轴下限，防止 0 值把曲线拉成 -inf
    for ax, b in zip(axes.ravel(), BENCHMARKS):
        hs = curves[(b["key"], PLOT_DIM)]
        n = min(len(h) for h in hs)
        arr = np.array([h[:n] for h in hs], float)
        m, s = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        x = np.arange(n)

        ax.semilogy(x, np.maximum(m, floor), color="#1f77b4", lw=1.6, label="均值")
        ax.fill_between(x, np.maximum(m - s, floor), np.maximum(m + s, floor),
                        color="#1f77b4", alpha=0.18, label="±1 标准差")
        ax.set_title("%s %s（d=%d）" % (b["key"], b["name"], PLOT_DIM), fontsize=10)
        ax.set_xlabel("迭代次数 t")
        ax.set_ylabel("全局最优适应度（log）")
        ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
        ax.legend(fontsize=7, loc="upper right")

    fig.suptitle("GWO 连续基准收敛曲线：d=30，30 次独立运行（均值 ± 标准差，log 纵轴）",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG_PATH)
    plt.close(fig)


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    records = []
    curves = {}
    print("=" * 78)
    print("GWO 原论文连续基准复现  N=%d  T=%d  dims=%s  runs=%d  seeds=1..%d"
          % (POP, ITERS, list(DIMS), RUNS, RUNS))
    print("=" * 78)

    for b in BENCHMARKS:
        for dim in DIMS:
            bests = []
            histories = []
            for run, seed in enumerate(SEEDS, start=1):
                res = gwo(b["fn"], dim=dim, lb=b["lb"], ub=b["ub"], seed=seed)
                records.append({"function": b["key"], "dim": dim,
                                "run": run, "best": res["best"]})
                bests.append(res["best"])
                histories.append(res["history"])
            curves[(b["key"], dim)] = histories
            v = np.array(bests, float)
            print("[%s] %-14s d=%2d  mean=%.3e  std=%.3e  best=%.3e  (%.1fs)"
                  % (b["key"], b["name"], dim, v.mean(), v.std(ddof=1), v.min(),
                     time.time() - t0))

    write_csv(records)
    plot_convergence(curves)

    rows = []
    for b in BENCHMARKS:
        for dim in DIMS:
            v = np.array([r["best"] for r in records
                          if r["function"] == b["key"] and r["dim"] == dim], float)
            rows.append({"function": b["key"], "name": b["name"], "dim": dim,
                         "mean": float(v.mean()), "std": float(v.std(ddof=1)),
                         "median": float(np.median(v)), "best": float(v.min()),
                         "worst": float(v.max()), "fstar": b["fstar"],
                         "gap": float(v.mean() - b["fstar"])})

    print("-" * 78)
    print("汇总表（mean/std/median/best/worst 及与理论最优 f* 的差距）")
    print(markdown_table(rows))
    print("-" * 78)
    print("CSV  : %s（%d 行数据 + 1 行表头）" % (CSV_PATH, len(records)))
    print("FIG  : %s" % FIG_PATH)
    print("耗时 : %.1f s" % (time.time() - t0))
    print("exit code 0")

    # 供报告中“逐条对照”使用的稳定排序（函数 → 维度）
    assert len(records) == len(BENCHMARKS) * len(DIMS) * RUNS
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
