# -*- coding: utf-8 -*-
"""统计核查：特征数配对检验、TOST/MDE 复核、预算与时间复核、独立性检查。

输出: results/sel_stats.csv, results/stats_checks.json
"""
import csv, json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
DELTA_EQ = 0.01
ALPHA = 0.05
POWER = 0.80

DS_ORDER = ["breast_cancer", "ionosphere", "sonar"]
SEL_PAIRS = [("BGWO-ALS", "BGWO_B"), ("BGWO-LSfix", "BGWO_B"), ("BGWO-LSstag", "BGWO_B"),
             ("BGWO-ALS", "BGWO-LSfix"), ("BGWO-ALS", "BGWO-LSstag")]


def load():
    rows = {}
    with open(os.path.join(RES, "runs_als.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["algo"])
            rows.setdefault(key, {})[(int(r["repeat"]), int(r["fold"]))] = r
    return rows


def units(rows, ds, algo):
    return rows[(ds, algo)]


def paired(rows, ds, a, b, field, agg=np.mean):
    ua, ub = units(rows, ds, a), units(rows, ds, b)
    keys = sorted(set(ua) & set(ub))
    diffs, per_rep = [], {}
    for k in keys:
        va = agg(float(ua[k][field])) if field == "sel_list" else float(ua[k][field])
        vb = agg(float(ub[k][field])) if field == "sel_list" else float(ub[k][field])
        diffs.append(va - vb)
        per_rep.setdefault(k[0], []).append(va - vb)
    d = np.array(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1)
    tq90 = stats.t.ppf(0.95, n - 1)
    # Wilcoxon
    nz = d[np.abs(d) > 1e-12]
    if len(nz) >= 5:
        p_w = float(stats.wilcoxon(nz, method="approx").pvalue)
    else:
        p_w = float("nan")
    dz = mean / sd if sd > 0 else float("nan")
    # Cliff's delta
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    ties = n - wins - losses
    cliff = (wins - losses) / n
    rep_diff = {r: float(np.mean(v)) for r, v in sorted(per_rep.items())}
    rv = np.array(list(rep_diff.values()), dtype=float)
    p_rep = float(stats.ttest_1samp(rv, 0.0).pvalue) if len(rv) >= 3 else float("nan")
    p_rep_sign = float(stats.binomtest(int((rv > 0).sum()), len(rv), 0.5).pvalue) if len(rv) >= 3 else float("nan")
    return dict(n=n, mean_a=float(np.mean([float(units(rows, ds, a)[k][field]) for k in keys])),
                mean_b=float(np.mean([float(units(rows, ds, b)[k][field]) for k in keys])),
                mean_diff=mean, sd_diff=sd, ci95_lo=mean - tq * se, ci95_hi=mean + tq * se,
                ci90_lo=mean - tq90 * se, ci90_hi=mean + tq90 * se,
                p_wilcoxon=p_w, cohen_dz=dz, cliff_delta=cliff,
                wins=wins, losses=losses, ties=ties,
                repeat_means=rep_diff, p_repeat_t=p_rep, p_repeat_sign=p_rep_sign)


def holm(pvals):
    idx = [i for i, p in enumerate(pvals) if p == p]
    out = [float("nan")] * len(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    run = 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[i])
        run = max(run, adj)
        out[i] = run
    return out


def tost(d, delta):
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    if se == 0:
        return 0.0, 0.0, 0.0, True
    t1 = (mean + delta) / se          # H0: mean <= -delta
    p1 = 1.0 - stats.t.cdf(t1, df)
    t2 = (mean - delta) / se          # H0: mean >= +delta
    p2 = stats.t.cdf(t2, df)
    p_tost = max(p1, p2)
    return p_tost, p1, p2, bool(p_tost < ALPHA)


def mde(d, alpha=ALPHA, power=POWER):
    n = len(d)
    sd = float(d.std(ddof=1))
    df = n - 1
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * sd / np.sqrt(n))


def main():
    rows = load()
    out_sel, out_f1, out_cost, out_tost, out_mde = [], [], [], [], []

    for ds in DS_ORDER:
        fam = []
        for a, b in SEL_PAIRS:
            st = paired(rows, ds, a, b, "n_selected")
            st.update(dataset=ds, a=a, b=b, metric="n_selected", rel=(st["mean_diff"] / st["mean_b"] if st["mean_b"] else float("nan")))
            fam.append(st)
        for st in fam:
            st["p_holm"] = None
        ps = [s["p_wilcoxon"] for s in fam]
        for s, ph in zip(fam, holm(ps)):
            s["p_holm"] = ph
        out_sel.extend(fam)

        # F1: ALS vs BGWO_B, TOST + MDE
        ua, ub = units(rows, ds, "BGWO-ALS"), units(rows, ds, "BGWO_B")
        keys = sorted(set(ua) & set(ub))
        d = np.array([float(ua[k]["test_f1"]) - float(ub[k]["test_f1"]) for k in keys])
        st = paired(rows, ds, "BGWO-ALS", "BGWO_B", "test_f1")
        p_tost, p1, p2, eq = tost(d, DELTA_EQ)
        st.update(dataset=ds, p_tost=p_tost, p_tost_upper=p1, p_tost_lower=p2,
                  equivalent_window=eq,
                  equivalent_ci90=bool(st["ci90_lo"] > -DELTA_EQ and st["ci90_hi"] < DELTA_EQ))
        out_f1.append(st)
        out_tost.append(dict(dataset=ds, mean_diff=st["mean_diff"], se=st["sd_diff"] / np.sqrt(len(d)),
                             n=len(d), p_tost=p_tost, equivalent=eq,
                             ci90=[st["ci90_lo"], st["ci90_hi"]], ci95=[st["ci95_lo"], st["ci95_hi"]],
                             delta=DELTA_EQ))
        out_mde.append(dict(dataset=ds, alpha=ALPHA, power=POWER, n=len(d), sd_diff=st["sd_diff"],
                            mde_f1=mde(d), mde_sel=mde(np.array([float(ua[k]["n_selected"]) - float(ub[k]["n_selected"]) for k in keys]))))

        # 预算与时间复核
        for field, name in [("evals", "总评价次数"), ("ls_evals", "局部搜索评价次数"), ("time", "运行时间(s)")]:
            cc = paired(rows, ds, "BGWO-ALS", "BGWO_B", field)
            cc.update(dataset=ds, metric=field, label=name)
            out_cost.append(cc)

    # 写 CSV
    sel_fields = ["dataset", "a", "b", "metric", "n", "mean_a", "mean_b", "mean_diff", "rel",
                  "sd_diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi", "cohen_dz", "cliff_delta",
                  "wins", "losses", "ties", "p_wilcoxon", "p_holm", "p_repeat_t", "p_repeat_sign"]
    with open(os.path.join(RES, "sel_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sel_fields, extrasaction="ignore")
        w.writeheader()
        for r in out_sel:
            w.writerow(r)

    payload = dict(delta_eq=DELTA_EQ, alpha=ALPHA, power=POWER,
                   sel_comparisons=out_sel, f1_als_vs_bgwo=[{k: v for k, v in s.items() if k != "repeat_means"} for s in out_f1],
                   tost=out_tost, mde=out_mde,
                   cost=[{k: v for k, v in s.items() if k != "repeat_means"} for s in out_cost],
                   independence=dict(n_units=25, design="5 repeats x 5 folds 嵌套交叉验证",
                                     note="折与重复相关，非独立样本；补充按重复聚合(n=5)的稳健性检验"))
    with open(os.path.join(RES, "stats_checks.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("=== 特征数配对（a - b）===")
    for s in out_sel:
        print("%-12s %-13s vs %-13s %.3f-%.3f=%+.3f (%+.1f%%) 95%%CI[%+.2f,%+.2f] p=%.4f holm=%.4f n=%d" % (
            s["dataset"], s["a"], s["b"], s["mean_a"], s["mean_b"], s["mean_diff"], 100 * s["rel"],
            s["ci95_lo"], s["ci95_hi"], s["p_wilcoxon"], s["p_holm"], s["n"]))
    print("\n=== TOST / MDE (F1, ALS vs BGWO) ===")
    for t, m in zip(out_tost, out_mde):
        print("%-12s diff=%+.4f p_tost=%.3f eq=%s ci90=[%+.4f,%+.4f] MDE=%0.4f (sd=%.4f)" % (
            t["dataset"], t["mean_diff"], t["p_tost"], t["equivalent"], t["ci90"][0], t["ci90"][1], m["mde_f1"], m["sd_diff"]))
    print("\n=== 预算与时间（ALS - BGWO）===")
    for c in out_cost:
        print("%-12s %-16s %+.2f 95%%CI[%+.2f,%+.2f] p=%.4f" % (
            c["dataset"], c["label"], c["mean_diff"], c["ci95_lo"], c["ci95_hi"], c["p_wilcoxon"]))
    print("\n=== 重复级稳健性（n_selected, ALS - BGWO）===")
    for s in out_sel:
        if s["a"] == "BGWO-ALS" and s["b"] == "BGWO_B":
            print("%-12s per-repeat %s p_t=%.4f p_sign=%.3f" % (
                s["dataset"], ["%+.2f" % v for v in s["repeat_means"].values()], s["p_repeat_t"], s["p_repeat_sign"]))


if __name__ == "__main__":
    main()
