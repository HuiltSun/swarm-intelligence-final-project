#!/usr/bin/env bash
# BGWO-ALS 主实验：8 种方法 x 3 数据集 x 5 次重复，24 分片并行
set -u
PY="C:/Users/Admin/miniconda3/python.exe"
SHARDS=24
mkdir -p logs
export PYTHONIOENCODING=utf-8
ALGOS="SVM BGWO_B BGWO-LSfix BGWO-LSstag BGWO-ALS BPSO_B BACO_B AD-BGWO"
for k in $(seq 0 $((SHARDS-1))); do
  "$PY" src/experiment.py --tag als --shards $SHARDS --shard $k \
      --algos $ALGOS --repeats 5 > "logs/als_$k.log" 2>&1 &
done
wait
"$PY" src/merge_parts.py als
echo "ALL DONE"
