"""论文/PPT 用图：收敛曲线、多样性曲线、性能与压缩率柱状图。"""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

from config import FIG_DIR, RESULT_DIR

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
rcParams["figure.dpi"] = 150

ALGOS = ["BGWO", "AD-BGWO", "BPSO", "BACO"]
COLORS = {"SVM": "#7f7f7f", "BGWO": "#1f77b4", "AD-BGWO": "#d62728",
          "BPSO": "#2ca02c", "BACO": "#ff7f0e"}
NAME_CN = {"breast_cancer": "Breast Cancer (WDBC)",
           "ionosphere": "Ionosphere", "sonar": "Sonar"}
MARKERS = {"BGWO": "o", "AD-BGWO": "s", "BPSO": "^", "BACO": "d"}


def load():
    with open(RESULT_DIR / "runs_main.csv", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    with open(RESULT_DIR / "curves_main.json", encoding="utf-8") as f:
        curves = json.load(f)
    return runs, curves


def fig_convergence(curves, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.2))
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        for algo in ALGOS:
            hs = [c["history"] for c in curves
                  if c["dataset"] == ds and c["algo"] == algo and c["history"]]
            if not hs:
                continue
            n = min(len(h) for h in hs)
            arr = np.array([h[:n] for h in hs], float)
            m, s = arr.mean(0), arr.std(0, ddof=1)
            x = np.arange(n)
            ax.plot(x, m, label=algo, color=COLORS[algo], lw=1.6)
            ax.fill_between(x, m - s, m + s, color=COLORS[algo], alpha=0.15)
        ax.set_title(NAME_CN.get(ds, ds), fontsize=10)
        ax.set_xlabel("迭代代数 t")
        ax.set_ylabel("最优适应度 J")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = FIG_DIR / "fig1_convergence.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_diversity(curves, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.2))
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        for algo in ["BGWO", "AD-BGWO"]:
            ds_ = [c["diversity"] for c in curves
                   if c["dataset"] == ds and c["algo"] == algo and c["diversity"]]
            if not ds_:
                continue
            n = min(len(d) for d in ds_)
            arr = np.array([d[:n] for d in ds_], float)
            ax.plot(np.arange(n), arr.mean(0), label=algo, color=COLORS[algo], lw=1.6)
        ax.set_title(NAME_CN.get(ds, ds), fontsize=10)
        ax.set_xlabel("迭代代数 t")
        ax.set_ylabel("种群多样性 D(t)")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = FIG_DIR / "fig2_diversity.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _bar(ax, runs, datasets, key, ylabel, order, scale=1.0):
    width = 0.8 / len(order)
    for i, algo in enumerate(order):
        means, errs = [], []
        for ds in datasets:
            v = [float(r[key]) * scale for r in runs
                 if r["dataset"] == ds and r["algo"] == algo]
            means.append(np.mean(v) if v else np.nan)
            errs.append(np.std(v, ddof=1) if len(v) > 1 else 0.0)
        x = np.arange(len(datasets)) + (i - (len(order) - 1) / 2) * width
        ax.bar(x, means, width, yerr=errs, capsize=2.5, label=algo,
               color=COLORS[algo], alpha=0.9, edgecolor="black", linewidth=0.4)
    ax.set_xticks(np.arange(len(datasets)))
    ax.set_xticklabels([NAME_CN.get(d, d) for d in datasets], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3, ls=":")
    ax.legend(fontsize=7, ncol=2)


def fig_performance(runs, datasets):
    order = ["SVM"] + ALGOS
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    _bar(axes[0], runs, datasets, "test_f1", "测试集 Macro-F1", order)
    axes[0].set_title("(a) 分类性能", fontsize=10)
    _bar(axes[1], runs, datasets, "ratio", "被选特征比例", ALGOS, scale=100.0)
    axes[1].set_title("(b) 特征压缩率（%）", fontsize=10)
    fig.tight_layout()
    p = FIG_DIR / "fig3_performance.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_tradeoff(runs, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.2))
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        for algo in ALGOS:
            rs = [r for r in runs if r["dataset"] == ds and r["algo"] == algo]
            if not rs:
                continue
            ax.scatter([100 * float(r["ratio"]) for r in rs],
                       [float(r["test_f1"]) for r in rs],
                       s=16, alpha=0.65, color=COLORS[algo], label=algo,
                       marker=MARKERS[algo])
        ax.set_title(NAME_CN.get(ds, ds), fontsize=10)
        ax.set_xlabel("被选特征比例 (%)")
        ax.set_ylabel("测试集 Macro-F1")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7)
    fig.tight_layout()
    p = FIG_DIR / "fig4_tradeoff.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    runs, curves = load()
    datasets = sorted({r["dataset"] for r in runs},
                      key=lambda d: ["breast_cancer", "ionosphere", "sonar"].index(d)
                      if d in ["breast_cancer", "ionosphere", "sonar"] else 9)
    paths = [fig_convergence(curves, datasets), fig_diversity(curves, datasets),
             fig_performance(runs, datasets), fig_tradeoff(runs, datasets)]
    for p in paths:
        print("图已生成:", p)


if __name__ == "__main__":
    main()
