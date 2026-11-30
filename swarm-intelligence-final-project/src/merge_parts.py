"""合并分片结果：runs_<tag>_part*.csv -> runs_<tag>.csv"""
import csv
import glob
import json
import sys
from pathlib import Path

from config import RESULT_DIR

FIELDS = ["dataset", "algo", "repeat", "fold", "seed", "n_features", "n_selected",
          "ratio", "test_acc", "test_f1", "test_balacc", "test_precision", "test_recall",
          "best_fit", "evals", "hits", "ls_trigger", "ls_evals", "ls_accept", "ls_delta",
          "time"]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    parts = sorted(glob.glob(str(RESULT_DIR / ("runs_%s_part*.csv" % tag))))
    rows, curves, keyed = [], [], set()
    for p in parts:
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row["dataset"], row["algo"], row["repeat"], row["fold"])
                if key in keyed:
                    continue
                keyed.add(key)
                rows.append(row)
        cpath = Path(str(p).replace("runs_", "curves_").replace(".csv", ".json"))
        if cpath.exists():
            with open(cpath, encoding="utf-8") as f:
                curves.extend(json.load(f))
    rows.sort(key=lambda r: (r["dataset"], r["algo"], int(r["repeat"]), int(r["fold"])))
    out = RESULT_DIR / ("runs_%s.csv" % tag)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in FIELDS})
    with open(RESULT_DIR / ("curves_%s.json" % tag), "w", encoding="utf-8") as f:
        json.dump(curves, f)
    print("合并 %d 个分片 -> %s (%d 行, %d 条曲线)" % (len(parts), out, len(rows), len(curves)))


if __name__ == "__main__":
    main()
