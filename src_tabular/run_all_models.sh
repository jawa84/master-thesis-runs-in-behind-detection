#!/bin/bash
# All models for the three matchings overlap, argmaxIoU and coverIoU, then the reports.
#   setsid nohup ./run_all_models.sh > <log> 2>&1 < /dev/null &
# Tabular models first, then gnn_all_tab (the only GNN variant that reads the feature tables), then the other GNNs.
# src_GNN/train.py caches finished folds by the number of candidates only, so remove old folds after a change of the
# candidates. A report is written only if every prediction file is newer than the start of this run.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
E=${RIB_CONDA_ENVS:-$HOME/miniforge3/envs}
FINAL=$ROOT/data/results/xgBoost/final
MATCHINGS="coverIoU argmaxIoU overlap"
for m in $MATCHINGS; do mkdir -p $FINAL/stage2_$m/compare; done
START=$FINAL/.run_start; touch $START
export HF_HUB_OFFLINE=1
use() { export RIB_GT_MATCHING=$1 RIB_STAGE2_OUTPUT_DIR=$FINAL/stage2_$1; }
stamp() { echo "$(date '+%d.%m %H:%M') $*"; }
stamp start

cd $ROOT/src_tabular
( export HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
  for m in $MATCHINGS; do use $m
    $E/tabicl/bin/python compare_models.py predict tabicl 1 > $RIB_STAGE2_OUTPUT_DIR/compare/tabicl.log 2>&1; stamp "$m tabicl rc $?"
  done ) &
for m in $MATCHINGS; do use $m
  $E/tabpfn/bin/python compare_models.py predict tabpfn 0 > $RIB_STAGE2_OUTPUT_DIR/compare/tabpfn.log 2>&1; stamp "$m tabpfn rc $?"
done
for m in $MATCHINGS; do use $m
  $E/xgboost/bin/python compare_models.py predict xgboost > $RIB_STAGE2_OUTPUT_DIR/compare/xgboost.log 2>&1; stamp "$m xgboost rc $?"
done
wait
stamp "tabular done"

cd $ROOT/src_GNN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # GNN only; TabICL fails with it
for m in $MATCHINGS; do use $m; : > $RIB_STAGE2_OUTPUT_DIR/compare/gnn_variants.log; done
for variants in "gnn_all_tab" "gnn gnn_all gnn_all_pre gnn_all_pre_tuned"; do
  for m in $MATCHINGS; do use $m
    $E/gnn/bin/python train.py $variants >> $RIB_STAGE2_OUTPUT_DIR/compare/gnn_variants.log 2>&1; stamp "$m $variants rc $?"
  done
done
stamp "gnn done"

cd $ROOT/src_tabular
for m in $MATCHINGS; do use $m
  missing=""
  for model in xgboost tabpfn tabicl gnn gnn_all gnn_all_tab gnn_all_pre gnn_all_pre_tuned; do
    [ $RIB_STAGE2_OUTPUT_DIR/compare/${model}_predictions.csv -nt $START ] || missing="$missing $model"
  done
  if [ -n "$missing" ]; then stamp "$m NO REPORT, predictions not renewed:$missing"; continue; fi
  $E/xgboost/bin/python compare_models.py report > $RIB_STAGE2_OUTPUT_DIR/compare/report.log 2>&1; stamp "$m report rc $?"
done
stamp "ALL DONE"
