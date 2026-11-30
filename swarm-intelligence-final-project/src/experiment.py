"""主实验：外层分层 5 折 x 3 次重复，算法之间共享同一数据划分。

用法：
    python src/experiment.py                 # 完整实验（并行）
    python src/experiment.py --tag smoke --datasets breast_cancer --repeats 1 --algos BGWO AD-BGWO SVM
"""
import argparse
import csv
import json
import time

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import (ALPHA, DATASETS, INNER_FOLDS, OUTER_FOLDS, PROBLEMS,
                    REPEATS, RESULT_DIR, SEEDS)
from datasets import load_dataset
from fitness import FoldFitness
from optimizers import run_algo

FIELDS = ["dataset", "algo", "repeat", "fold", "seed", "n_features", "n_selected",
          "ratio", "test_acc", "test_f1", "test_balacc", "test_precision", "test_recall",
          "best_fit", "evals", "hits", "ls_trigger", "ls_evals", "ls_accept", "ls_delta",
          "time"]


def test_metrics(Xtr, ytr, Xte, yte, mask):
    if int(mask.sum()) == 0:
        mask = np.ones(Xtr.shape[1], np.int8)
    cols = mask.astype(bool)
    clf = SVC(kernel="rbf", C=1.0, gamma="scale").fit(Xtr[:, cols], ytr)
    pred = clf.predict(Xte[:, cols])
    return {
        "test_acc": accuracy_score(yte, pred),
        "test_balacc": balanced_accuracy_score(yte, pred),
        "test_f1": f1_score(yte, pred, average="macro", zero_division=0),
        "test_precision": precision_score(yte, pred, average="macro", zero_division=0),
        "test_recall": recall_score(yte, pred, average="macro", zero_division=0),
    }


def run_task(task):
    dataset, algo, repeat = task
    X, y, _ = load_dataset(dataset)
    skf = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEEDS[repeat])
    rows, curves = [], []
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        scaler = StandardScaler().fit(X[tr])
        Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        seed = SEEDS[repeat] * 1000 + fold * 17 + 1
        fit = FoldFitness(Xtr, y[tr], ALPHA, INNER_FOLDS, seed)
        if algo == "SVM":
            mask = np.ones(X.shape[1], np.int8)
            res = {"best_mask": mask, "best_fit": float(fit(mask)),
                   "history": [], "diversity": [], "evals": 0, "hits": 0,
                   "time": 0.0}
        else:
            res = run_algo(algo, fit, X.shape[1], seed)
        mask = res["best_mask"]
        m = test_metrics(Xtr, y[tr], Xte, y[te], mask)
        rows.append({
            "dataset": dataset, "algo": algo, "repeat": repeat, "fold": fold,
            "seed": seed, "n_features": X.shape[1], "n_selected": int(mask.sum()),
            "ratio": float(mask.mean()), **m,
            "best_fit": float(res["best_fit"]), "evals": int(res["evals"]),
            "hits": int(res.get("hits", 0)),
            "ls_trigger": int(res.get("ls_triggers", 0)),
            "ls_evals": int(res.get("ls_evals", 0)),
            "ls_accept": int(res.get("ls_accepts", 0)),
            "ls_delta": float(res.get("ls_delta_sum", 0.0)),
            "time": float(res["time"]),
        })
        curves.append({"dataset": dataset, "algo": algo, "repeat": repeat,
                       "fold": fold, "history": res["history"],
                       "diversity": res["diversity"]})
    return rows, curves


def main():
    """分片顺序执行。并行由外部多个进程完成（沙箱禁止命名管道，进程池不可用）。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--algos", nargs="*", default=["SVM"] + PROBLEMS)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    tasks = [(d, a, r) for d in args.datasets
             for a in args.algos for r in range(args.repeats)]
    if args.shards > 1:
        tasks = [t for i, t in enumerate(tasks) if i % args.shards == args.shard]
    suffix = "" if args.shards == 1 else "_part%d" % args.shard
    print("分片 %d/%d | 任务数: %d" % (args.shard, args.shards, len(tasks)), flush=True)

    t0 = time.time()
    rows, curves = [], []
    for i, task in enumerate(tasks, 1):
        r, c = run_task(task)
        rows.extend(r)
        curves.extend(c)
        print("  [%d/%d] %s" % (i, len(tasks), task), flush=True)

    path = RESULT_DIR / ("runs_%s%s.csv" % (args.tag, suffix))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in FIELDS})
    with open(RESULT_DIR / ("curves_%s%s.json" % (args.tag, suffix)), "w",
              encoding="utf-8") as f:
        json.dump(curves, f)
    print("完成，用时 %.1f s -> %s (%d 行)" % (time.time() - t0, path, len(rows)))


if __name__ == "__main__":
    main()
