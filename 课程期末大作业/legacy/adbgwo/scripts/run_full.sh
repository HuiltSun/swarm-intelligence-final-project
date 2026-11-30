#!/usr/bin/env bash
set -u
PY="C:/Users/Admin/miniconda3/python.exe"
SHARDS=24
mkdir -p logs
export ABG_POP=20
export ABG_ITERS=30
export PYTHONIOENCODING=utf-8
for k in $(seq 0 $((SHARDS-1))); do
  "$PY" src/experiment.py --tag main --shards $SHARDS --shard $k \
      --algos SVM BGWO AD-BGWO BPSO BACO --repeats 3 > "logs/part_$k.log" 2>&1 &
done
wait
"$PY" src/merge_parts.py main
echo "ALL DONE"
