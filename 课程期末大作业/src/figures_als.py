"""BGWO-ALS 图表：主结果、收敛曲线、局部搜索诊断、配对差值森林图。"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from config import FIG_DIR, RESULT_DIR

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

C = {"SVM": "#9CA3AF", "BGWO_B": "#1F77B4", "BGWO-LSfix": "#9467BD",
     "BGWO-LSstag": "#2CA02C", "BGWO-ALS": "#D62728", "BPSO_B": "#8C564B",
     "BACO_B": "#FF7F0E", "AD-BGWO": "#7F7F7F"}
LAB = {"SVM": "SVM 全特征", "BGWO_B": "BGWO", "BGWO-LSfix": "BGWO+固定LS",
       "BGWO-LSstag": "BGWO+停滞LS", "BGWO-ALS": "BGWO-ALS", "BPSO_B": "BPSO",
       "BACO_B": "BACO", "AD-BGWO": "AD-BGWO(历史)"}
DS = {"breast_cancer": "Breast Cancer (WDBC)", "ionosphere": "Ionosphere", "sonar": "Sonar"}
MAIN = ["SVM", "BGWO_B", "BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS", "BPSO_B", "BACO_B"]


def read_csv(name):
    import csv
    with open(RESULT_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fig_main(rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    dsets = [d for d in DS if any(r["dataset"] == d for r in rows)]
    w = 0.8 / len(MAIN)
    for ax, key, lab in ((axes[0], "f1_mean", "测试集 Macro-F1"),
                         (axes[1], "ratio_mean", "被选特征比例（%）")):
        for j, algo in enumerate(MAIN):
            xs, ys, es = [], [], []
            for i, ds in enumerate(dsets):
                rec = [r for r in rows if r["dataset"] == ds and r["algo"] == algo]
                if not rec:
                    continue
                xs.append(i + (j - (len(MAIN) - 1) / 2) * w)
                ys.append(float(rec[0][key]) * (100 if key == "ratio_mean" else 1))
                es.append(float(rec[0]["f1_std"]) * (100 if key == "ratio_mean" else 1))
            ax.bar(xs, ys, w, yerr=es, capsize=2, label=LAB[algo], color=C[algo],
                   edgecolor="white", linewidth=0.6)
        ax.set_xticks(range(len(dsets)))
        ax.set_xticklabels([DS[d] for d in dsets], fontsize=9)
        ax.set_ylabel(lab, fontsize=10)
        ax.grid(axis="y", ls=":", alpha=0.45)
        if key == "f1_mean":
            ax.set_ylim(0.70, 1.0)
        ax.legend(fontsize=7, ncol=2, frameon=False, loc="lower left")
    fig.suptitle("八种方法在三数据集上的性能与压缩率（均值±标准差，n=25 折）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_als_main.png", dpi=200)
    plt.close(fig)


def fig_conv(curves):
    dsets = [d for d in DS if any(c["dataset"] == d for c in curves)]
    fig, axes = plt.subplots(1, len(dsets), figsize=(5.2 * len(dsets), 3.9), squeeze=False)
    for ax, ds in zip(axes[0], dsets):
        for algo in ["BGWO_B", "BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS"]:
            seqs = [c["history"] for c in curves
                    if c["dataset"] == ds and c["algo"] == algo and c["history"]]
            if not seqs:
                continue
            L = min(len(s) for s in seqs)
            M = np.array([s[:L] for s in seqs], float)
            x = np.linspace(0, 1, L)
            ax.plot(x, M.mean(axis=0), label=LAB[algo], color=C[algo], lw=1.7)
            if M.shape[0] > 1:
                ax.fill_between(x, M.mean(0) - M.std(0), M.mean(0) + M.std(0),
                                color=C[algo], alpha=0.12)
        ax.set_title(DS[ds], fontsize=11)
        ax.set_xlabel("归一化评价预算", fontsize=10)
        ax.set_ylabel("最优适应度 J", fontsize=10)
        ax.grid(ls=":", alpha=0.45)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_als_conv.png", dpi=200)
    plt.close(fig)


def fig_ls(diag):
    algs = ["BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS"]
    dsets = [d for d in DS if any(r["dataset"] == d for r in diag)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for ax, key, lab in ((axes[0], "ls_trigger", "局部搜索触发次数"),
                         (axes[1], "ls_accept_rate", "接受率（接受/触发）"),
                         (axes[2], "ls_evals", "局部搜索消耗的评价次数")):
        w = 0.8 / len(algs)
        for j, algo in enumerate(algs):
            xs, ys = [], []
            for i, ds in enumerate(dsets):
                rec = [r for r in diag if r["dataset"] == ds and r["algo"] == algo]
                if not rec:
                    continue
                xs.append(i + (j - (len(algs) - 1) / 2) * w)
                ys.append(float(rec[0][key]))
            ax.bar(xs, ys, w, label=LAB[algo], color=C[algo], edgecolor="white", linewidth=0.6)
        ax.set_xticks(range(len(dsets)))
        ax.set_xticklabels([DS[d] for d in dsets], fontsize=9)
        ax.set_ylabel(lab, fontsize=10)
        ax.grid(axis="y", ls=":", alpha=0.45)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("局部搜索诊断：触发、接受与预算占用（每折平均）", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_als_ls.png", dpi=200)
    plt.close(fig)


def fig_diff(stats_path):
    with open(stats_path, encoding="utf-8") as f:
        blob = json.load(f)
    comps = [c for c in blob["comparisons"] if c["a"] in ("BGWO-ALS", "BGWO-LSstag", "BGWO-LSfix")]
    if not comps:
        return
    comps.sort(key=lambda c: (c["a"], c["dataset"]))
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(comps) + 1.8))
    ax.axvspan(-0.01, 0.01, color="#E5E7EB", zorder=0, label="等价界 ±0.01")
    ax.axvline(0, color="#374151", lw=1)
    for i, c in enumerate(comps):
        y = len(comps) - i - 1
        lo, hi = c["ci90_lo"], c["ci90_hi"]
        ax.plot([lo, hi], [y, y], color=C.get(c["a"], "#333"), lw=2.2)
        ax.plot([c["mean_diff"]], [y], "o", color=C.get(c["a"], "#333"), ms=6)
        ax.text(0.034, y, "%s  p=%.3f" % (DS.get(c["dataset"], c["dataset"]),
                                          c["p_wilcoxon"] if c["p_wilcoxon"] is not None else 1.0),
                fontsize=8, va="center", color="#4B5563")
    ax.set_yticks([])
    ax.set_xlim(-0.06, 0.06)
    ax.set_xlabel("配对 F1 差值（相对 BGWO，均值与 90% CI）", fontsize=10)
    ax.set_title("相对 BGWO 的配对差值：90% CI 是否落入等价界", fontsize=11)
    ax.grid(axis="x", ls=":", alpha=0.4)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_als_diff.png", dpi=200)
    plt.close(fig)


def main():
    tag = "als"
    rows = read_csv("summary_%s.csv" % tag)
    diag = read_csv("diag_%s.csv" % tag)
    with open(RESULT_DIR / ("curves_%s.json" % tag), encoding="utf-8") as f:
        curves = json.load(f)
    fig_main(rows)
    fig_conv(curves)
    fig_ls(diag)
    fig_diff(RESULT_DIR / ("stats_%s.json" % tag))
    print("已生成 fig_als_main / fig_als_conv / fig_als_ls / fig_als_diff")


if __name__ == "__main__":
    main()
