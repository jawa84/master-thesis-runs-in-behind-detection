"""Effect of the threshold on the longitudinal displacement on both rule sets (run level).

Usage (environment ``xgboost``):
    python longitudinal_threshold.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import rules_eval
import rules_highestprec
import rules_lowestfn
import run_level
from rule_influence import conditions

THRESHOLDS_M = (-np.inf, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)
REFERENCE_M = 1.5

warnings.filterwarnings("ignore")
runs = rules_eval.load_runs("coverIoU")
for column in ("crossed_line", "beyond_line_end"):
    runs[column] = runs[column].astype(str).str.lower().eq("true")
annotations = run_level.load_annotations()
for label, rule_set, high_precision in (("lowestFN", rules_lowestfn, False), ("highestPrec", rules_highestprec, True)):
    rule_conditions = conditions(runs, rule_set, high_precision)
    # the condition label contains the current threshold
    longitudinal_key = next(k for k in rule_conditions if k.startswith("def direction: longitudinal"))
    others = np.logical_and.reduce([v for k, v in rule_conditions.items() if k != longitudinal_key])
    rows = []
    for threshold in THRESHOLDS_M:
        kept = runs[others & (runs.longitudinal_displacement_m > threshold).to_numpy()]
        metrics = rules_eval.run_metrics(kept, annotations)
        rows.append(
            dict(threshold=threshold, events=metrics["kept"], tp=metrics["tp"], fp=metrics["fp"], f1=metrics["f1"])
        )
    table = pd.DataFrame(rows)
    table[f"runs_lost_vs_{REFERENCE_M}"] = int(table.loc[table.threshold == REFERENCE_M, "tp"].iloc[0]) - table.tp
    print(f"\n== {label}\n{table.round(4).to_string(index=False)}")
