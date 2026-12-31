"""Workload of a manual review after the pre-filter (lowestFN).

Usage (environment ``xgboost``):
    python lowestfn_workload.py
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
import rules_lowestfn
import run_level
from rule_influence import conditions

OUT_FILE = f"{REPO_ROOT}/data/results/rules/analysis/lowestfn_workload.csv"
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
FPS = 25

warnings.filterwarnings("ignore")
runs = rules_eval.load_runs("coverIoU")
for column in ("crossed_line", "beyond_line_end"):
    runs[column] = runs[column].astype(str).str.lower().eq("true")
annotations = run_level.load_annotations()
kept = np.logical_and.reduce(list(conditions(runs, rules_lowestfn, False).values()))
rows = []
for match in sorted(runs.match_id.unique()) + ["all"]:
    in_match = (runs.match_id == match).to_numpy() if match != "all" else np.ones(len(runs), bool)
    match_annotations = annotations if match == "all" else annotations[annotations.match_id == match]
    metrics = rules_eval.run_metrics(runs[in_match & kept], match_annotations)
    minutes = runs[in_match].groupby(["match_id", "half"]).end_frame.max().sum() / FPS / 60
    rows.append(
        dict(
            match=match,
            minutes=round(minutes),
            segments=int(in_match.sum()),
            kept_segments=int((in_match & kept).sum()),
            events=metrics["kept"],
            annotations=metrics["gt"],
            found=metrics["tp"],
            missed=metrics["fn"],
            events_per_90=round(metrics["kept"] / minutes * 90),
            annotations_per_90=round(metrics["gt"] / minutes * 90),
            segment_share_kept=round((in_match & kept).sum() / in_match.sum(), 4),
            precision=round(metrics["precision"], 3),
        )
    )
table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(OUT_FILE, index=False)
