"""统计汇总：均值/标准差/95%CI、特征压缩率、Wilcoxon 符号秩检验。"""
import csv
import json
from collections import defaultdict

import numpy as np

from config import RESULT_DIR

ORDER = ["SVM", "BGWO", "AD-BGWO", "BPSO", "BACO"]


def load(tag="main"):
    with open(RESULT_DIR / ("runs_%s.csv" % tag), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ci95(vals):
    vals = np.asarray(vals, float)
    if len(vals) < 2:
        return 0.0
    return float(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))


def main():
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    rows = load(tag)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["algo"])].append(r)

    out = []
    header = ["dataset", "algo", "n_runs", "f1_mean", "f1_std", "f1_ci",
              "acc_mean", "acc_std", "prec_mean", "rec_mean",
              "sel_mean", "sel_std", "ratio_mean", "fit_mean", "evals", "time"]
    out.append(header)
    for (ds, algo), rs in sorted(groups.items(),
                                 key=lambda kv: (kv[0][0], ORDER.index(kv[0][1])
                                                 if kv[0][1] in ORDER else 99)):
        f1 = [float(r["test_f1"]) for r in rs]
        out.append([
            ds, algo, len(rs), round(np.mean(f1), 4), round(np.std(f1, ddof=1), 4),
            round(ci95(f1), 4),
            round(np.mean([float(r["test_acc"]) for r in rs]), 4),
            round(np.std([float(r["test_acc"]) for r in rs], ddof=1), 4),
            round(np.mean([float(r["test_precision"]) for r in rs]), 4),
            round(np.mean([float(r["test_recall"]) for r in rs]), 4),
            round(np.mean([float(r["n_selected"]) for r in rs]), 2),
            round(np.std([float(r["n_selected"]) for r in rs], ddof=1), 2),
            round(np.mean([float(r["ratio"]) for r in rs]), 4),
            round(np.mean([float(r["best_fit"]) for r in rs]), 4),
            int(np.mean([float(r["evals"]) for r in rs])),
            round(np.mean([float(r["time"]) for r in rs]), 2),
        ])

    with open(RESULT_DIR / ("summary_%s.csv" % tag), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out)

    # 配对检验：同一 (repeat, fold) 上的 macro-F1
    tests = []
    try:
        from scipy.stats import wilcoxon
        for ds in sorted({r["dataset"] for r in rows}):
            def series(algo):
                d = {(r["repeat"], r["fold"]): float(r["test_f1"])
                     for r in rows if r["dataset"] == ds and r["algo"] == algo}
                return d
            present = sorted({r["algo"] for r in rows if r["dataset"] == ds})
            ref = "A_BGWO" if "A_BGWO" in present else "AD-BGWO"
            a = series(ref)
            for other in [x for x in present if x != ref]:
                b = series(other)
                keys = sorted(set(a) & set(b))
                x = np.array([a[k] for k in keys])
                y = np.array([b[k] for k in keys])
                if len(keys) >= 6 and np.any(x - y):
                    stat, p = wilcoxon(x, y)
                else:
                    stat, p = float("nan"), float("nan")
                tests.append({"dataset": ds, "pair": ref + " vs " + other,
                              "n": len(keys), "mean_diff": round(float(np.mean(x - y)), 4),
                              "p_value": round(float(p), 4) if p == p else None})
    except ImportError:
        tests.append({"error": "scipy 不可用"})

    with open(RESULT_DIR / ("stats_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(tests, f, ensure_ascii=False, indent=2)

    print("已写入 summary_%s.csv / stats_%s.json" % (tag, tag))
    for t in tests:
        print(t)


if __name__ == "__main__":
    main()
