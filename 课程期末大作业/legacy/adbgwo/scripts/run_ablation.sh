#!/usr/bin/env bash
set -u
PY="C:/Users/Admin/miniconda3/python.exe"
SHARDS=24
for k in $(seq 0 $((SHARDS-1))); do
  "$PY" src/ablation.py --tag ablation --shards $SHARDS --shard $k > "logs/abl_$k.log" 2>&1 &
done
wait
"$PY" src/merge_parts.py ablation
echo "ABLATION DONE"
