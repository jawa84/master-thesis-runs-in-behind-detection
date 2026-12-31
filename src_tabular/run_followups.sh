#!/bin/bash
# Follow-up analyses of the final models (coverIoU), then the pipeline on the unlabelled match J03WOY.
#   setsid nohup ./run_followups.sh > <log> 2>&1 < /dev/null &
ROOT=$(cd "$(dirname "$0")/.." && pwd)
E=${RIB_CONDA_ENVS:-$HOME/miniforge3/envs}
export RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=$ROOT/data/results/xgBoost/final/stage2_coverIoU
export HF_HUB_OFFLINE=1
L=$RIB_STAGE2_OUTPUT_DIR/compare/followups; mkdir -p $L
stamp() { echo "$(date '+%d.%m %H:%M') $*"; }
X=$ROOT/src_tabular; G=$ROOT/src_GNN
stamp start
( cd $X
  $E/tabpfn/bin/python tabpfn_importance.py 0 > $L/tabpfn_importance.log 2>&1; stamp "tabpfn importance rc $?"
  $E/tabpfn/bin/python no_prefilter_score_tabpfn.py 0 > $L/tabpfn_all_segments.log 2>&1; stamp "tabpfn all segments rc $?"
  $E/tabpfn/bin/python seed_spread_tabpfn.py 0 > $L/tabpfn_seeds.log 2>&1; stamp "tabpfn seeds rc $?"
  $E/xgboost/bin/python xgboost_importance.py 0 > $L/xgboost_importance.log 2>&1; stamp "xgboost importance rc $?" ) &
( cd $G
  $E/gnn/bin/python importance.py 1 > $L/gnn_importance.log 2>&1; stamp "gnn importance rc $?" )
wait
cd $G
$E/gnn/bin/python seed_spread_gnn.py > $L/gnn_seed_spread.log 2>&1; stamp "gnn seed spread rc $?"
$E/gnn/bin/python no_prefilter_score_gnn.py 1 > $L/gnn_all_segments.log 2>&1; stamp "gnn all segments rc $?"
cd $X
for s in no_prefilter_eval balanced_accuracy seed_match_spread; do
  $E/xgboost/bin/python $s.py > $L/$s.log 2>&1; stamp "$s rc $?"
done
stamp "follow-ups done"
cd $ROOT/src_pipeline && ./run_pipeline.sh J03WOY > $L/pipeline_J03WOY.log 2>&1; stamp "pipeline J03WOY rc $?"
stamp end
