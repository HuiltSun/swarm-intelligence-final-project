"""生成《大作业实验演示》单文件 HTML。

所有数字直接读取 results/ 下的结果文件，模板见 demo_template.html。
输出：大作业实验演示.html（无外部依赖，file:// 直接打开）。
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from config import DATASETS, RESULT_DIR, ROOT

OUT = ROOT / "大作业实验演示.html"
TPL = Path(__file__).resolve().parent / "demo_template.html"

# 与 figures_als.py / 论文保持一致的标签与配色
METHODS = [
    ("SVM", "SVM 全特征", "#9CA3AF"),
    ("BGWO_B", "BGWO", "#1F77B4"),
    ("BGWO-LSfix", "BGWO+固定LS", "#9467BD"),
    ("BGWO-LSstag", "BGWO+停滞LS", "#2CA02C"),
    ("BGWO-ALS", "BGWO-ALS", "#D62728"),
    ("BPSO_B", "BPSO", "#8C564B"),
    ("BACO_B", "BACO", "#FF7F0E"),
    ("AD-BGWO", "AD-BGWO（历史）", "#7F7F7F"),
]

DATASET_META = {
    "breast_cancer": {"name": "Breast Cancer (WDBC)", "short": "WDBC", "task": "二分类 · 恶性/良性"},
    "ionosphere": {"name": "Ionosphere", "short": "Ionosphere", "task": "二分类 · 电离层回波"},
    "sonar": {"name": "Sonar", "short": "Sonar", "task": "二分类 · 声呐目标"},
}

CURVE_POINTS = 61


def read_csv(name):
    with open(RESULT_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x, default=0.0):
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def rnd(v, d=4):
    return None if v is None else round(float(v), d)


def dataset_dims():
    dims = {}
    for ds in DATASETS:
        with open(ROOT / "data" / f"{ds}.csv", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            n = sum(1 for _ in reader)
        dims[ds] = {"n_features": len(header) - 1, "n_samples": n}
    return dims


def aggregate_curves():
    """按 (数据集, 算法) 把 25 条轨迹重采样到统一进度后取均值与 ±1σ 带。"""
    with open(RESULT_DIR / "curves_als.json", encoding="utf-8") as f:
        curves = json.load(f)
    grid = np.linspace(0.0, 1.0, CURVE_POINTS)
    grouped = {}
    for rec in curves:
        seg = rec.get("history") or []
        if len(seg) < 2:
            continue
        grouped.setdefault((rec["dataset"], rec["algo"]), []).append(seg)

    out = {}
    for (ds, algo), runs in grouped.items():
        arr = np.empty((len(runs), CURVE_POINTS))
        gens = []
        for i, seg in enumerate(runs):
            y = np.asarray(seg, dtype=float)
            x = np.linspace(0.0, 1.0, len(y))
            arr[i] = np.interp(grid, x, y)
            gens.append(len(y))
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0)
        out.setdefault(ds, {})[algo] = {
            "x": [round(float(v), 4) for v in grid],
            "mean": [rnd(v) for v in mean],
            "lo": [rnd(v) for v in mean - sd],
            "hi": [rnd(v) for v in mean + sd],
            "gens": round(float(np.mean(gens)), 1),
            "runs": len(runs),
        }
    return out


def main():
    dims = dataset_dims()
    summary_rows = read_csv("summary_als.csv")
    diag_rows = read_csv("diag_als.csv")
    with open(RESULT_DIR / "stats_als.json", encoding="utf-8") as f:
        stats = json.load(f)
    with open(RESULT_DIR / "stats_checks.json", encoding="utf-8") as f:
        checks = json.load(f)

    summary = []
    for r in summary_rows:
        summary.append({
            "ds": r["dataset"], "algo": r["algo"], "n": int(r["n"]),
            "f1": rnd(r["f1_mean"]), "sd": rnd(r["f1_std"]), "ci": rnd(r["f1_ci95"]),
            "balacc": rnd(r["balacc_mean"]), "ratio": rnd(r["ratio_mean"]),
            "sel": rnd(r["sel_mean"], 2), "time": rnd(r["time_s"], 2),
            "evals": int(r["evals"]),
            "lsTrigger": rnd(r["ls_trigger"], 2), "lsEvals": rnd(r["ls_evals"], 1),
            "lsAccept": rnd(r["ls_accept"], 2),
        })

    diag = []
    for r in diag_rows:
        diag.append({
            "ds": r["dataset"], "algo": r["algo"],
            "trigger": rnd(r["ls_trigger"], 2), "evals": rnd(r["ls_evals"], 1),
            "rate": rnd(r["ls_accept_rate"], 3), "delta": rnd(r["ls_delta_mean"]),
        })

    want = {"BGWO-ALS", "BGWO-LSfix", "BGWO-LSstag"}
    f1diff = []
    for c in stats["comparisons"]:
        if c["a"] in want and c["b"] == "BGWO_B" and c.get("metric") == "test_f1":
            f1diff.append({
                "ds": c["dataset"], "algo": c["a"],
                "mean": rnd(c["mean_diff"]), "lo": rnd(c["ci90_lo"]), "hi": rnd(c["ci90_hi"]),
                "p": rnd(c["p_wilcoxon"]), "holm": rnd(c["p_holm"]),
                "tost": rnd(c["p_tost"]), "eq": bool(c.get("equivalent_within_0.01")),
                "wins": c["wins"], "losses": c["losses"], "ties": c["ties"],
                "dz": rnd(c["cohen_dz"], 3), "mde": rnd(c.get("mde80")),
            })

    seldiff = []
    for c in checks["sel_comparisons"]:
        if c["a"] in want and c["b"] == "BGWO_B":
            seldiff.append({
                "ds": c["dataset"], "algo": c["a"],
                "mean": rnd(c["mean_diff"], 2), "lo": rnd(c["ci95_lo"], 2),
                "hi": rnd(c["ci95_hi"], 2), "p": rnd(c["p_wilcoxon"]),
                "holm": rnd(c["p_holm"]), "rel": rnd(c["rel"], 4),
                "wins": c["wins"], "losses": c["losses"], "ties": c["ties"],
                "dz": rnd(c["cohen_dz"], 3),
            })

    tost = [{"ds": t["dataset"], "p": rnd(t["p_tost"]), "eq": bool(t["equivalent"]),
             "mean": rnd(t["mean_diff"]), "lo": rnd(t["ci90"][0]), "hi": rnd(t["ci90"][1]),
             "delta": t["delta"]} for t in checks["tost"]]

    mde = [{"ds": m["dataset"], "f1": rnd(m["mde_f1"]), "sel": rnd(m["mde_sel"], 2)}
           for m in checks["mde"]]

    friedman = stats["friedman"]

    data = {
        "meta": {
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "budget": 630, "alpha": 0.8, "pop": 20,
            "seeds": [11, 23, 37, 53, 71],
            "outerFolds": 5, "innerFolds": 3, "repeats": 5,
            "pairs": 25, "lsCap": 15, "stagThreshold": 5,
            "totalSamples": sum(d["n_samples"] for d in dims.values()),
        },
        "datasets": [
            {"id": ds, "name": DATASET_META[ds]["name"], "short": DATASET_META[ds]["short"],
             "task": DATASET_META[ds]["task"], **dims[ds]}
            for ds in DATASETS
        ],
        "methods": [{"id": mid, "label": lab, "color": col} for mid, lab, col in METHODS],
        "summary": summary,
        "diag": diag,
        "curves": aggregate_curves(),
        "f1diff": f1diff,
        "seldiff": seldiff,
        "tost": tost,
        "mde": mde,
        "friedman": {"stat": friedman["statistic"], "p": friedman["p_value"],
                     "ranks": friedman["mean_ranks"], "blocks": friedman["n_blocks"]},
    }

    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TPL.read_text(encoding="utf-8")
    html = html.replace("%%DATA%%", blob).replace("%%STAMP%%", data["meta"]["generated"])
    OUT.write_text(html, encoding="utf-8")
    print("已生成 %s（%.1f KB，600 行结果 / 600 条曲线按数据集-算法聚合）"
          % (OUT, OUT.stat().st_size / 1024))


if __name__ == "__main__":
    main()
