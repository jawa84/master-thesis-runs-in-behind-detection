"""Influence of every single condition of both rule sets, run level, on all four matches.

Usage (environment ``xgboost``):
    python rule_influence.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import rules_eval
import rules_highestprec
import rules_lowestfn
import run_level

OUT = f"{REPO_ROOT}/data/results/rules/analysis/rule_influence_"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
pd.set_option("display.width", 220)  # also applies to the scripts that import this module


def conditions(d, mod, high):
    """Boolean mask of every single condition of a rule set.

    Args:
        d: Segment table (crossed_line and beyond_line_end as booleans).
        mod: Rule module (rules_lowestfn or rules_highestprec), for its thresholds.
        high: True for the conditions of highestPrec.

    Returns:
        Dict condition label -> boolean array (NaN counts as False).
    """
    ov = (d.n_opp_passed >= 1) | d.crossed_line | d.beyond_line_end
    fast = (d.peak_velocity >= mod.FAST_MIN_PEAK_KMH) & (d.line_gap_min_m <= mod.FAST_MAX_LINE_GAP_M)
    slow = (d.peak_velocity >= mod.SLOW_MIN_PEAK_KMH) & (d.line_gap_min_m <= mod.SLOW_MAX_LINE_GAP_M)
    c = {
        "pre: no goalkeeper": d.position != "TW",
        "pre: ball alive at start": d.ball_alive_start == 1,
        "def possession: poss_frac_run >= 0.2": d.poss_frac_run >= mod.RIB_MIN_POSSESSION_FRAC,
        "def ball control: ball_near_frac_run": d.ball_near_frac_run < mod.RIB_MAX_BALL_NEAR_FRAC,
        "def direction: |angle| <= 85": d.run_angle_attack_deg.abs() <= mod.RIB_MAX_ANGLE,
        f"def direction: longitudinal > {mod.RIB_MIN_LONGITUDINAL_M} m": d.longitudinal_displacement_m
        > mod.RIB_MIN_LONGITUDINAL_M,
        "def dynamic: speed category running/sprinting": d.speed_category.isin(mod.RIB_SPEED_CATEGORIES),
        "def dynamic: fast | slow (peak speed x line gap)": fast | slow,
        "def distance: distance_m >= 2.5": d.distance_m >= mod.MIN_DISTANCE_M,
        "rib: ahead of ball (ball_x_rel_end >= -10)": d.ball_x_rel_end_m >= mod.MIN_BALL_X_REL_END_M,
        "rib: end_teammates_within_10m <= 2": d.end_teammates_within_10m <= mod.MAX_END_TEAMMATES_10M,
    }
    if high:
        c["def possession: poss_frac_run_hyb >= 0.3"] = d.poss_frac_run_hyb >= mod.RIB_MIN_POSSESSION_FRAC_HYB
        c["def dynamic: peak_metaPowerWkg >= 57"] = d.peak_metaPowerWkg >= mod.MIN_PEAK_META_POWER_WKG
        c["def influence: overcome | line_retreat >= 2"] = ov | (d.line_retreat_m >= mod.MIN_LINE_RETREAT_M)
        c["rib: third_end in M/A"] = d.third_end.isin(mod.RIB_THIRDS_END)
    else:
        c["def influence: overcome | line_retreat >= 2 | retreat_delta >= 1"] = (
            ov
            | (d.line_retreat_m >= mod.MIN_LINE_RETREAT_M)
            | (d.nearest_opp_retreat_delta_mps >= mod.MIN_NEAREST_RETREAT_DELTA_MPS)
        )
    return {k: v.fillna(False).to_numpy() for k, v in c.items()}


def run(df, mask, ann):
    return rules_eval.run_metrics(df[mask], ann)


if __name__ == "__main__":
    ann = run_level.load_annotations()
    df = rules_eval.load_runs("coverIoU")
    for c in ("crossed_line", "beyond_line_end"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    for label, mod, high in (("lowestFN", rules_lowestfn, False), ("highestPrec", rules_highestprec, True)):
        conds = conditions(df, mod, high)
        full = np.logical_and.reduce(list(conds.values()))
        ref = run(df, full, ann)
        rows = []
        for name in conds:
            without = run(df, np.logical_and.reduce([v for k, v in conds.items() if k != name]), ann)
            rows.append(
                dict(
                    condition=name,
                    removed_alone=without["kept"] - ref["kept"],
                    runs_saved_if_dropped=without["tp"] - ref["tp"],
                    fp_removed_alone=without["fp"] - ref["fp"],
                    f1_without=without["f1"],
                    d_f1=ref["f1"] - without["f1"],
                )
            )
        table = pd.DataFrame(rows).sort_values("removed_alone", ascending=False).round(4)
        print(
            f"\n===== {label}: full rule set {ref['kept']} events, TP {ref['tp']}, FP {ref['fp']}, F1 {ref['f1']:.4f}"
        )
        print(
            "leave-one-out: removed_alone = events only this condition removes; runs_saved_if_dropped = runs it costs;"
            " d_f1 = F1 with it minus F1 without it"
        )
        print(table.to_string(index=False))
        table.to_csv(f"{OUT}{label}.csv", index=False)
