#!/bin/bash
# Deep tabular baselines (MLP, FT-Transformer) for the three matchings: six jobs in parallel on two GPUs, then the
# reports. Output: data/results/xgBoost/final/stage2_<matching>/compare/
cd "$(dirname "$0")"; ROOT=$(cd .. && pwd)
PY=${RIB_CONDA_ENVS:-$HOME/miniforge3/envs}/tabNet/bin/python
i=0
for m in overlap argmaxIoU coverIoU; do
  for model in ftt mlp; do
    out=$ROOT/data/results/xgBoost/final/stage2_$m; mkdir -p $out/compare
    RIB_GT_MATCHING=$m RIB_STAGE2_OUTPUT_DIR=$out $PY deep_tabular.py predict $model $((i % 2)) \
      > $out/compare/$model.log 2>&1 &
    i=$((i + 1))
  done
done
wait
for m in overlap argmaxIoU coverIoU; do
  RIB_GT_MATCHING=$m RIB_STAGE2_OUTPUT_DIR=$ROOT/data/results/xgBoost/final/stage2_$m \
    $PY deep_tabular.py report > /dev/null 2>&1; echo "$m report rc $?"
done
echo "deep tabular done $(date +%H:%M)"
