#!/usr/bin/env bash
set -u
PY="C:/Users/Admin/miniconda3/python.exe"
SHARDS=24
for k in $(seq 0 $((SHARDS-1))); do
  "$PY" src/sensitivity.py --tag sens --shards $SHARDS --shard $k > "logs/sens_$k.log" 2>&1 &
done
wait
"$PY" src/merge_parts.py sens
echo "SENS DONE"
