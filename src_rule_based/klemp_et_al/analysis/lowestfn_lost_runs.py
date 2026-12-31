"""The annotated runs that the pre-filter (lowestFN) loses, their segments and the conditions that drop them.

Usage (environment ``xgboost``):
    python lowestfn_lost_runs.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import rules_eval
import rules_lowestfn
import run_level
from rule_influence import conditions

OUT = f"{REPO_ROOT}/data/results/rules/analysis/lowestfn_lost_runs.csv"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
FPS = run_level.FPS
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

ann = run_level.load_annotations()
raw = pd.read_csv(run_level.ANNOTATIONS_FILE)
for m, h in run_level.EXCLUDED_HALVES:
    raw = raw[~((raw.match_id == m) & (raw.half == h))]
raw = raw.reset_index(drop=True)
ann["player"] = raw["player"].values
ann["annotation_segment_id"] = raw["annotation_segment_id"].values

df = rules_eval.load_runs("coverIoU")
for c in ("crossed_line", "beyond_line_end"):
    df[c] = df[c].astype(str).str.lower().eq("true")
rule_conditions = conditions(df, rules_lowestfn, high=False)
kept_mask = np.logical_and.reduce(list(rule_conditions.values()))

events = run_level.merge_events(df[kept_mask].assign(score=1.0))
_, found = run_level.match_events(events, ann)
lost = ann[~ann.ann_id.isin(found)]
print(f"{len(lost)} annotations not found by lowestFN (run level)\n")

FEATURE_COLUMNS = [
    "duration_s",
    "peak_velocity",
    "speed_category",
    "line_gap_min_m",
    "distance_m",
    "longitudinal_displacement_m",
    "run_angle_attack_deg",
    "poss_frac_run",
    "ball_near_frac_run",
    "ball_alive_start",
    "ball_x_rel_end_m",
    "end_teammates_within_10m",
    "n_opp_passed",
    "line_retreat_m",
    "is_gt",
    "gt_ignore",
]
rows = []
for lost_run in lost.itertuples():
    overlapping = df[
        (df.match_id == lost_run.match_id)
        & (df.half == lost_run.half)
        & (df.team_ha == lost_run.team_ha)
        & (df.jID == lost_run.jID)
        & (df.end_frame >= lost_run.start_frame)
        & (df.start_frame <= lost_run.end_frame)
    ]
    for i, segment in overlapping.iterrows():
        inter = min(segment.end_frame, lost_run.end_frame) - max(segment.start_frame, lost_run.start_frame)
        union = (segment.end_frame - segment.start_frame) + (lost_run.end_frame - lost_run.start_frame) - inter
        failed = [k for k, v in rule_conditions.items() if not v[i]]
        rows.append(
            dict(
                match_id=lost_run.match_id,
                half=lost_run.half,
                team=lost_run.team_ha,
                jID=lost_run.jID,
                player=lost_run.player,
                annotation_segment_id=lost_run.annotation_segment_id,
                ann_start_s=round(lost_run.start_frame / FPS, 2),
                ann_end_s=round(lost_run.end_frame / FPS, 2),
                runId=segment.runId,
                seg_start_s=round(segment.start_frame / FPS, 2),
                seg_end_s=round(segment.end_frame / FPS, 2),
                iou=round(inter / union, 3),
                kept=bool(kept_mask[i]),
                failed_conditions="; ".join(failed),
                **{f: segment[f] for f in FEATURE_COLUMNS},
            )
        )
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
for key, group in out.groupby(["match_id", "half", "player", "annotation_segment_id"], sort=False):
    print(f"=== {key}  annotation {group.ann_start_s.iloc[0]}-{group.ann_end_s.iloc[0]} s (half time)")
    print(
        group[
            [
                "runId",
                "seg_start_s",
                "seg_end_s",
                "iou",
                "kept",
                "failed_conditions",
                "duration_s",
                "peak_velocity",
                "line_gap_min_m",
                "ball_alive_start",
                "poss_frac_run",
                "ball_x_rel_end_m",
                "is_gt",
            ]
        ].to_string(index=False)
    )
    print()
print(f"saved {OUT}")
