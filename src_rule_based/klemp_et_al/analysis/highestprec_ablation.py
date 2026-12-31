"""Ablation of the standalone rules (highestPrec): remove each rule, or add one more, run level, all four matches.

Usage (environment ``xgboost``):
    python highestprec_ablation.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
sys.argv = [sys.argv[0], "0.83"]
import highestprec_search
import run_level

df, ann = highestprec_search.BASE, run_level.load_annotations()
ov = (df.n_opp_passed >= 1) | df.crossed_line | df.beyond_line_end
FINAL = {
    "D dynamic: peak_metaPowerWkg >= 57": df.peak_metaPowerWkg >= 57,
    "D ball control: ball_near_frac_run < 0.5": df.ball_near_frac_run < 0.5,
    "D possession: poss_frac_run_hyb >= 0.3": df.poss_frac_run_hyb >= 0.3,
    "D influence: overcome | line_retreat_m >= 2": ov | (df.line_retreat_m >= 2),
    "R third_end in M/A": df.third_end.isin(["M", "A"]),
}
EXTRA = {
    "D influence: line_retreat >= 4, retreat_delta off": ov | (df.line_retreat_m >= 4),
    "D influence: line_retreat >= 6, retreat_delta off": ov | (df.line_retreat_m >= 6),
    "D influence: line_retreat >= 8, retreat_delta >= 3": ov
    | (df.line_retreat_m >= 8)
    | (df.nearest_opp_retreat_delta_mps >= 3),
    "D influence: line_retreat off, retreat_delta >= 4": ov | (df.nearest_opp_retreat_delta_mps >= 4),
    "D influence dropped (overcome only)": ov,
    "D direction: |angle| <= 75": df.abs_angle <= 75,
    "D direction: |angle| <= 70": df.abs_angle <= 70,
    "D direction: |angle| <= 45 (definition)": df.abs_angle <= 45,
    "D distance: distance_m >= 3 (definition)": df.distance_m >= 3,
    "D distance: distance_m >= 6": df.distance_m >= 6,
    "D closer to goal line: end < start goal-line distance": df.end_goalLine_distance_m < df.start_goalLine_distance_m,
    "D possession: team in possession at start": df.runner_team_in_possession_start,
    "D possession: poss_frac_run (DFL) >= 0.3": df.poss_frac_run >= 0.3,
    "D ball control: not carrier at start": ~df.A_runner_carrier_start,
    "D dynamic: peak_velocity >= 22": df.peak_velocity >= 22,
    "D dynamic: sprinting only": df.speed_category == "sprinting",
    "R end_teammates_within_10m <= 1": df.end_teammates_within_10m <= 1,
    "R line_gap_min_m <= 10": df.line_gap_min_m <= 10,
    "R line_gap_end_m <= 5": df.line_gap_end_m <= 5,
    "R third_start in M/A": df.third_start.isin(["M", "A"]),
    "R n_opp_ahead_start >= 1": df.n_opp_ahead_start >= 1,
    "R position not IVL/IVR": ~df.position.isin(["IVL", "IVR"]),
    "R duration_s <= 6": df.duration_s <= 6,
    "R possession_changes_in_win == 0": df.possession_changes_in_win == 0,
    "R alive_frac_run == 1": df.alive_frac_run >= 1,
    "R ball_x_rel_end_m >= 0": df.ball_x_rel_end_m >= 0,
}


def evaluate(mask):
    """Run-level metrics of the masked segments."""
    result = run_level.evaluate(df[np.asarray(mask)].assign(score=1.0), ann)
    f1 = 2 * result["recall"] * result["precision"] / (result["recall"] + result["precision"])
    return dict(
        events=result["events"],
        tp=result["tp"],
        fp=result["fp"],
        fn=result["annotations"] - result["tp"],
        precision=result["precision"],
        recall=result["recall"],
        f1=f1,
    )


def change_row(change, mask):
    """Metrics of a changed rule set and the difference to the final rule set."""
    result = evaluate(mask)
    return dict(
        change=change,
        **result,
        d_tp=result["tp"] - ref["tp"],
        d_fp=result["fp"] - ref["fp"],
        d_f1=result["f1"] - ref["f1"],
    )


base = np.ones(len(df), dtype=bool)
rows = [dict(step="base (lowestFN output)", **evaluate(base))]
mask = base.copy()
for name, rule in FINAL.items():
    mask &= rule.to_numpy()
    rows.append(dict(step="+ " + name, **evaluate(mask)))
final = mask
print("== final rule set, cumulative (in-sample, all 4 matches)")
print(pd.DataFrame(rows).round(4).to_string(index=False))

ref = evaluate(final)
rows = []
for name in FINAL:
    mask = base.copy()
    for other, rule in FINAL.items():
        if other != name:
            mask &= rule.to_numpy()
    rows.append(change_row("remove " + name, mask))
for name, rule in EXTRA.items():
    rows.append(
        change_row("add " + name, final & rule.fillna(False).to_numpy() if hasattr(rule, "fillna") else final & rule)
    )
print("\n== ablation against the final rule set")
print(pd.DataFrame(rows).round(4).to_string(index=False))
