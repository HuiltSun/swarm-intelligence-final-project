"""消融实验：A=BGWO / B=+多样性控制 / C=+停滞扰动 / D=两者同时（AD-BGWO）。

用法（分片并行，与主实验相同）：
    python src/ablation.py --shards 24 --shard 0
"""
import argparse
import csv
import json
import time

from config import ABLATION, DATASETS, REPEATS, RESULT_DIR
from experiment import FIELDS, run_task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ablation")
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--algos", nargs="*", default=ABLATION)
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
