#!/bin/bash
# Pipeline for a new match, without labels: raw match data in, proposed runs in behind out.
#
#   ./run_pipeline.sh <match_id>   (e.g. ./run_pipeline.sh J03WOY)
#
# Needs the files of the match in data/datasets/data_idsse (positions, match information, events) and its playing
# directions in resources/direction_idsse.json. The models are trained on the four annotated matches.
# Steps, each in its own conda environment:
#   1. discretization and features (step1_segments.py)
#   2. pre-filter and standalone rules (step2_rules.py): candidates.csv, highestprec_events.csv
#   3. model scores of the candidates (step3a_tabular.py, step3b_graphs.py and step3c_gnn.py)
#   4. ensemble, operating points and merge into events (step4_output.py): rib_proposals_<point>.csv
#   5. plausibility report and review sheet, without labels (step5_report.py): plausibility.txt, review_f1.csv
# Models, matching of the training labels and operating points: pipeline_config.json.
# Output folder: data/results/pipeline/<match_id>/
# Optional environment variables:
#   RIB_CONDA_ENVS: folder with the conda environments (default: ~/miniforge3/envs)
#   HF_HUB_CACHE: Hugging Face cache, used by TabICL (default: ~/.cache/huggingface/hub)
set -e
M=$1
[ -z "$M" ] && { echo "usage: $0 <match_id>"; exit 1; }
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
E=${RIB_CONDA_ENVS:-$HOME/miniforge3/envs}
[ -x "$E/xgboost/bin/python" ] || { echo "conda environments not found in $E: set RIB_CONDA_ENVS"; exit 1; }
CFG=pipeline_config.json
read_cfg() { $E/xgboost/bin/python -c "import json; c=json.load(open('$CFG')); print($1)"; }
export RIB_GT_MATCHING=$(read_cfg "c['matching']")
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}  # TabICL checkpoint
OUT=$ROOT/data/results/pipeline/$M
mkdir -p $OUT
echo "== $M: training labels $RIB_GT_MATCHING, models $(read_cfg "c['models']")" | tee $OUT/pipeline.log

[ -f $OUT/segments_features.csv ] || $E/discretization/bin/python step1_segments.py $M 2>&1 | grep -v Warning | tee -a $OUT/pipeline.log
$E/xgboost/bin/python step2_rules.py $M 2>&1 | tee -a $OUT/pipeline.log
for model in $(read_cfg "' '.join(c['models'])"); do
  case $model in
    xgboost|tabpfn|tabicl)
      $E/$model/bin/python step3a_tabular.py $model $M 2>&1 | grep -v Warning | tee -a $OUT/pipeline.log ;;
    gnn*)
      [ -f $OUT/graphs_$M.npz ] || $E/discretization/bin/python step3b_graphs.py $M 2>&1 | tee -a $OUT/pipeline.log
      $E/gnn/bin/python step3c_gnn.py $model $M $(read_cfg "' '.join(map(str, c.get('gnn_params', {}).get('$model', [])))") \
        2>&1 | grep -v Warning | tee -a $OUT/pipeline.log ;;
  esac
done
$E/xgboost/bin/python step4_output.py $M 2>&1 | tee -a $OUT/pipeline.log
$E/xgboost/bin/python step5_report.py $M --point f1 2>&1 | grep -v Warning > /dev/null  # plausibility.txt, review_f1.csv
echo "done: $OUT (rib_proposals_*.csv = ML proposals, highestprec_events.csv = rule-based proposals, plausibility.txt + review_f1.csv = checks)" | tee -a $OUT/pipeline.log
