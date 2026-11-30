"""BGWO-ALS 统计汇总：描述统计、配对检验、效应量、TOST 等价检验、Friedman+Holm、局部搜索诊断。

用法：python src/summarize_als.py [tag]
输出：results/summary_als.csv、results/stats_als.json、results/diag_als.csv、results/mde_als.json
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

from config import RESULT_DIR

ORDER = ["SVM", "BGWO_B", "BGWO-LSfix", "BGWO-LSstag", "BGWO-ALS", "BPSO_B", "BACO_B", "AD-BGWO"]
REF = "BGWO_B"
DELTA_EQ = 0.01      # TOST 等价界（Macro-F1）
ALPHA = 0.05


def load(tag):
    with open(RESULT_DIR / ("runs_%s.csv" % tag), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["repeat"] = int(r["repeat"])
        r["fold"] = int(r["fold"])
    return rows


def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return 0.0
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def series(rows, ds, algo, metric="test_f1"):
    return {(r["repeat"], r["fold"]): float(r[metric])
            for r in rows if r["dataset"] == ds and r["algo"] == algo}


def paired_test(rows, ds, a, b, metric="test_f1"):
    sa, sb = series(rows, ds, a, metric), series(rows, ds, b, metric)
    keys = sorted(set(sa) & set(sb))
    if len(keys) < 6:
        return None
    x = np.array([sa[k] for k in keys])
    y = np.array([sb[k] for k in keys])
    d = x - y
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    try:
        p_w = float(stats.wilcoxon(x, y).pvalue)
    except ValueError:
        p_w = float("nan")
    # Cliff's delta（非参数效应量）
    gt = float(np.sum(d > 0))
    lt = float(np.sum(d < 0))
    cliff = (gt - lt) / n
    # TOST：H0: |mean| >= delta
    df = n - 1
    t1 = (d.mean() + DELTA_EQ) / se
    t2 = (d.mean() - DELTA_EQ) / se
    p_lower = float(stats.t.sf(t1, df))
    p_upper = float(stats.t.cdf(t2, df))
    p_tost = max(p_lower, p_upper)
    ci90 = stats.t.ppf(0.95, df) * se
    return {"dataset": ds, "a": a, "b": b, "metric": metric, "n": n,
            "mean_a": round(float(x.mean()), 4), "mean_b": round(float(y.mean()), 4),
            "mean_diff": round(float(d.mean()), 4), "sd_diff": round(float(d.std(ddof=1)), 4),
            "ci95_diff": round(ci95(d), 4),
            "ci90_lo": round(float(d.mean() - ci90), 4),
            "ci90_hi": round(float(d.mean() + ci90), 4),
            "cohen_dz": round(float(d.mean() / d.std(ddof=1)), 3) if d.std(ddof=1) > 0 else None,
            "cliff_delta": round(cliff, 3),
            "wins": int(gt), "losses": int(lt), "ties": int(n - gt - lt),
            "p_wilcoxon": round(p_w, 4) if p_w == p_w else None,
            "p_tost": round(p_tost, 4),
            "equivalent_within_0.01": bool((d.mean() - ci90) > -DELTA_EQ
                                            and (d.mean() + ci90) < DELTA_EQ),
            "mde80": round(float(2.802 * d.std(ddof=1) / np.sqrt(n)), 4)}


def holm(pvals):
    """Holm-Bonferroni 校正，返回校正后 p 值（同序）。"""
    idx = np.argsort(pvals)
    m = len(pvals)
    out = np.ones(m)
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, val)
        out[i] = prev
    return out


def describe(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["algo"])].append(r)
    out = []
    diag = []
    for (ds, algo), rs in sorted(groups.items(),
                                 key=lambda kv: (kv[0][0],
                                                 ORDER.index(kv[0][1]) if kv[0][1] in ORDER else 99)):
        f1 = [float(r["test_f1"]) for r in rs]
        bal = [float(r["test_balacc"]) for r in rs]
        ratio = [float(r["ratio"]) for r in rs]
        sel = [float(r["n_selected"]) for r in rs]
        ev = [float(r["evals"]) for r in rs]
        hits = [float(r.get("hits") or 0) for r in rs]
        trig = [float(r.get("ls_trigger") or 0) for r in rs]
        lsev = [float(r.get("ls_evals") or 0) for r in rs]
        lsacc = [float(r.get("ls_accept") or 0) for r in rs]
        lsd = [float(r.get("ls_delta") or 0) for r in rs]
        tm = [float(r["time"]) for r in rs]
        out.append([ds, algo, len(rs),
                    round(np.mean(f1), 4), round(np.std(f1, ddof=1), 4), round(ci95(f1), 4),
                    round(np.mean(bal), 4), round(np.mean(ratio), 4), round(np.mean(sel), 2),
                    int(round(np.mean(ev))), int(round(np.mean(hits))),
                    round(np.mean(trig), 2), round(np.mean(lsev), 1),
                    round(np.mean(lsacc), 2), round(np.mean(lsd), 4),
                    round(np.mean(tm), 2)])
        diag.append({"dataset": ds, "algo": algo,
                     "ls_trigger": round(np.mean(trig), 2),
                     "ls_evals": round(np.mean(lsev), 1),
                     "ls_accept": round(np.mean(lsacc), 2),
                     "ls_accept_rate": round(float(np.mean(lsacc)) / max(1e-9, np.mean(trig)), 3) if np.mean(trig) > 0 else 0.0,
                     "ls_delta_mean": round(np.mean(lsd), 4),
                     "evals": round(np.mean(ev), 1),
                     "cache_hits": round(np.mean(hits), 1)})
    return out, diag


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "als"
    rows = load(tag)
    datasets = sorted({r["dataset"] for r in rows})
    algos = [a for a in ORDER if any(r["algo"] == a for r in rows)]
    others = sorted({r["algo"] for r in rows} - set(algos))
    algos += others

    table, diag = describe(rows)
    header = ["dataset", "algo", "n", "f1_mean", "f1_std", "f1_ci95", "balacc_mean",
              "ratio_mean", "sel_mean", "evals", "cache_hits", "ls_trigger",
              "ls_evals", "ls_accept", "ls_delta", "time_s"]
    with open(RESULT_DIR / ("summary_%s.csv" % tag), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)

    with open(RESULT_DIR / ("diag_%s.csv" % tag), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diag[0].keys()))
        w.writeheader()
        w.writerows(diag)

    # ---------- 每个数据集内：全部方法 vs BGWO_B，Holm 校正 ----------
    stats_out = []
    for ds in datasets:
        block = []
        for other in [a for a in algos if a != REF]:
            t = paired_test(rows, ds, other, REF)
            if t:
                block.append(t)
        if block:
            ps = np.array([t["p_wilcoxon"] if t["p_wilcoxon"] is not None else 1.0
                           for t in block], float)
            adj = holm(ps)
            for t, padj in zip(block, adj):
                t["p_holm"] = round(float(padj), 4)
                t["significant_holm"] = bool(padj < ALPHA)
            stats_out.extend(block)

    # ---------- Friedman（以数据集为 block，方法为 treatment） ----------
    fried = {}
    common = [a for a in algos if all(any(r["dataset"] == ds and r["algo"] == a for r in rows)
                                      for ds in datasets)]
    if len(common) >= 3 and len(datasets) >= 3:
        mat = []
        for ds in datasets:
            vec = []
            for a in common:
                s = series(rows, ds, a)
                vec.append(np.mean(list(s.values())))
            mat.append(vec)
        mat = np.array(mat)
        ranks = np.array([stats.rankdata(-row) for row in mat])
        try:
            res = stats.friedmanchisquare(*[mat[:, j] for j in range(len(common))])
            fried = {"methods": common, "mean_ranks": {a: round(float(ranks[:, j].mean()), 2)
                                                       for j, a in enumerate(common)},
                     "statistic": round(float(res.statistic), 3), "p_value": round(float(res.pvalue), 4),
                     "n_blocks": len(datasets), "note": "仅 3 个数据集作为 block，功效很低，仅作参考"}
        except Exception as exc:
            fried = {"error": str(exc)}

    # ---------- MDE（最小可检测效应） ----------
    mde = []
    for ds in datasets:
        t = paired_test(rows, ds, "BGWO-ALS", REF)
        if t:
            mde.append({"dataset": ds, "n": t["n"], "sd_diff": t["sd_diff"],
                        "mde80_delta0.01": t["mde80"],
                        "note": "n=25 配对、α=0.05、power=80% 时可检出的最小 |ΔF1|"})

    with open(RESULT_DIR / ("stats_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump({"comparisons": stats_out, "friedman": fried, "mde": mde,
                   "ref": REF, "delta_eq": DELTA_EQ}, f, ensure_ascii=False, indent=2)

    print("已写入 summary_%s.csv / diag_%s.csv / stats_%s.json" % (tag, tag, tag))
    print("%-14s %-12s %6s %8s %8s %8s" % ("dataset", "algo", "n", "F1", "ratio", "ls_trig"))
    for row in table:
        print("%-14s %-12s %6d %8.4f %8.3f %8.1f" % (row[0], row[1], row[2], row[3], row[7], row[11]))
    print()
    for t in stats_out:
        print("%-14s %-12s diff=%+.4f ci90=[%+.4f,%+.4f] dz=%s p=%.4f holm=%.4f eq=%s"
              % (t["dataset"], t["a"], t["mean_diff"], t["ci90_lo"], t["ci90_hi"],
                 t["cohen_dz"], t["p_wilcoxon"] or 1.0, t["p_holm"], t["equivalent_within_0.01"]))


if __name__ == "__main__":
    main()
