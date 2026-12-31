"""Effect of the merge into events and of the match criterion on the run-level results of both rule sets.

Usage (environment ``xgboost``):
    python merge_bias.py
"""

import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_tabular")
import run_level

RULE_OUTPUTS = {
    "lowestFN": f"{REPO_ROOT}/src_rule_based/klemp_et_al/coverIoU/runs_behind_klemp_merged_influence.csv",
    "highestPrec": f"{REPO_ROOT}/data/results/rules/highestPrec/coverIoU/runs_behind_klemp_highestPrec.csv",
}
COLUMNS = ["gap_frames", "min_iou", "events", "tp", "fp", "recall", "precision", "f1", "median_duration_s"]

annotations = run_level.load_annotations()
pd.set_option("display.width", 200)
for name, path in RULE_OUTPUTS.items():
    kept = pd.read_csv(path, low_memory=False, usecols=run_level.KEY + ["start_frame", "end_frame"]).assign(score=1.0)
    table = pd.DataFrame(run_level.sensitivity(kept, annotations, name))
    table["f1"] = 2 * table.precision * table.recall / (table.precision + table.recall)
    print(f"== {name}")
    print(table[COLUMNS].round(3).to_string(index=False))
