"""补充图：消融实验与参数敏感性。"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIG_DIR, RESULT_DIR
from figures import NAME_CN, rcParams

rcParams["axes.unicode_minus"] = False

ABL_LABEL = {"A_BGWO": "A: BGWO", "B_div": "B: +多样性", "C_stag": "C: +扰动",
             "D_full": "D: 完整(AD-BGWO)"}
ABL_COLOR = {"A_BGWO": "#1f77b4", "B_div": "#9467bd", "C_stag": "#2ca02c",
             "D_full": "#d62728"}
SENS_ORDER = ["BGWO", "AD-BGWO", "AD-BGWO:eta=0.5", "AD-BGWO:eta=2.0",
              "AD-BGWO:d_min=0.15", "AD-BGWO:d_min=0.30"]
SENS_LABEL = {"BGWO": "BGWO", "AD-BGWO": "AD-BGWO (η=1, D_min=0.05)",
              "AD-BGWO:eta=0.5": "η=0.5", "AD-BGWO:eta=2.0": "η=2.0",
              "AD-BGWO:d_min=0.15": "D_min=0.15",
              "AD-BGWO:d_min=0.30": "D_min=0.30"}


def _load(tag):
    with open(RESULT_DIR / ("runs_%s.csv" % tag), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _stats(runs, ds, algo, key):
    v = [float(r[key]) for r in runs if r["dataset"] == ds and r["algo"] == algo]
    return (np.mean(v) if v else np.nan), (np.std(v, ddof=1) if len(v) > 1 else 0.0)


def fig_ablation(runs, datasets):
    order = ["A_BGWO", "B_div", "C_stag", "D_full"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    w = 0.8 / len(order)
    for i, algo in enumerate(order):
        for ax, key, scale in ((axes[0], "test_f1", 1.0), (axes[1], "ratio", 100.0)):
            means = [_stats(runs, ds, algo, key)[0] * scale for ds in datasets]
            errs = [_stats(runs, ds, algo, key)[1] * scale for ds in datasets]
            x = np.arange(len(datasets)) + (i - 1.5) * w
            ax.bar(x, means, w, yerr=errs, capsize=2.5, label=ABL_LABEL[algo],
                   color=ABL_COLOR[algo], alpha=0.9, edgecolor="black", linewidth=0.4)
    for ax, ylabel, title, ylim in ((axes[0], "测试集 Macro-F1", "(a) 消融：分类性能", None),
                                    (axes[1], "被选特征比例 (%)", "(b) 消融：特征压缩率", None)):
        ax.set_xticks(np.arange(len(datasets)))
        ax.set_xticklabels([NAME_CN.get(d, d) for d in datasets], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3, ls=":")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylim(0.74, 0.99)
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    p = FIG_DIR / "fig5_ablation.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_sensitivity(runs, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.3))
    w = 0.8 / len(SENS_ORDER)
    colors = ["#7f7f7f", "#d62728", "#ff9896", "#aec7e8", "#98df8a", "#2ca02c"]
    for ax, ds in zip(np.atleast_1d(axes), datasets):
        for i, algo in enumerate(SENS_ORDER):
            m, s = _stats(runs, ds, algo, "test_f1")
            ax.bar(i, m, 0.7, yerr=s, capsize=2.5, color=colors[i],
                   edgecolor="black", linewidth=0.4)
        ax.set_xticks(range(len(SENS_ORDER)))
        ax.set_xticklabels([SENS_LABEL[a].replace(" (η=1, D_min=0.05)", "")
                            for a in SENS_ORDER], rotation=35, ha="right", fontsize=7)
        ax.set_title(NAME_CN.get(ds, ds), fontsize=10)
        ax.set_ylabel("测试集 Macro-F1")
        vals = [_stats(runs, ds, a, "test_f1") for a in SENS_ORDER]
        lo = min(m - s for m, s in vals)
        hi = max(m + s for m, s in vals)
        ax.set_ylim(max(0.0, lo - 0.01), hi + 0.01)
        ax.grid(axis="y", alpha=0.3, ls=":")
    fig.tight_layout()
    p = FIG_DIR / "fig6_sensitivity.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    ds_order = ["breast_cancer", "ionosphere", "sonar"]
    out = []
    try:
        runs = _load("ablation")
        out.append(fig_ablation(runs, ds_order))
    except FileNotFoundError:
        print("缺少 runs_ablation.csv，跳过消融图")
    try:
        runs = _load("sens")
        out.append(fig_sensitivity(runs, ds_order))
    except FileNotFoundError:
        print("缺少 runs_sens.csv，跳过敏感性图")
    for p in out:
        print("图已生成:", p)


if __name__ == "__main__":
    main()
