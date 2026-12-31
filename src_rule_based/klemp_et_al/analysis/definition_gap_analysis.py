"""Criteria of the definition and filters specific to runs in behind on the output of both rule sets.

Usage (environment ``xgboost``):
    python definition_gap_analysis.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import rules_eval
import run_level

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

PATHS = {
    "highestPrec": f"{REPO_ROOT}/data/results/rules/highestPrec/coverIoU/runs_behind_klemp_highestPrec.csv",
    "lowestFN": f"{REPO_ROOT}/src_rule_based/klemp_et_al/coverIoU/runs_behind_klemp_merged_influence.csv",
}
annotations = run_level.load_annotations()


METRICS = ("kept", "tp", "fp", "fn", "precision", "recall", "f1")


def run(kept):
    return rules_eval.run_metrics(kept, annotations)


def quantile(values, p):
    return np.nanquantile(values, p) if values.notna().any() else np.nan


def describe(df, cols):
    """Quantiles of annotated and other segments and the AUC of each numeric feature."""
    counted = df[rules_eval.label_mask(df)]
    y = counted["is_gt"].to_numpy()
    rows = []
    for col in cols:
        values = pd.to_numeric(counted[col], errors="coerce").astype(float)
        known = values.notna().to_numpy()
        auc = roc_auc_score(y[known], values[known]) if values[known].nunique() > 1 else np.nan
        gt, other = values[y == 1], values[y == 0]
        rows.append(
            dict(
                feature=col,
                nan=int((~known).sum()),
                auc=auc,
                gt_p02=quantile(gt, 0.02),
                gt_p10=quantile(gt, 0.10),
                gt_med=quantile(gt, 0.5),
                gt_p90=quantile(gt, 0.9),
                gt_p98=quantile(gt, 0.98),
                non_p10=quantile(other, 0.1),
                non_med=quantile(other, 0.5),
                non_p90=quantile(other, 0.9),
            )
        )
    return pd.DataFrame(rows).round(3)


def categorical(df, col):
    """Number of segments and share of annotated segments per category."""
    counted = df[rules_eval.label_mask(df)]
    table = counted.groupby(col)["is_gt"].agg(n="size", gt="sum")
    table["gt_rate"] = (table["gt"] / table["n"]).round(3)
    return table.sort_values("n", ascending=False)


def rule_table(df, rules):
    """Run-level metrics of the output and of the output with each single rule added."""
    base = run(df)
    rows = [dict(rule="(current output)", **{k: base[k] for k in METRICS})]
    for name, mask in rules:
        metrics = run(df[mask.fillna(False) if hasattr(mask, "fillna") else mask])
        rows.append(
            dict(
                rule=name,
                **{k: metrics[k] for k in METRICS},
                d_tp=metrics["tp"] - base["tp"],
                d_fp=metrics["fp"] - base["fp"],
            )
        )
    return pd.DataFrame(rows).round(4)


for label, path in PATHS.items():
    df = pd.read_csv(path, low_memory=False, dtype={"gt_ann": str})
    df["abs_angle"] = df["run_angle_attack_deg"].abs()
    df["abs_y_end"] = df["y_end"].abs()
    print(f"\n\n################ {label}: {len(df)} segments")

    num = [
        "abs_angle",
        "movement_to_goal_angle_deg",
        "distance_m",
        "longitudinal_displacement_m",
        "duration_s",
        "peak_velocity",
        "avg_velocity",
        "start_velocity",
        "rel_vel_increase",
        "abs_vel_increase",
        "peak_accel",
        "pre_run_start_vel",
        "pre_run_mean_vel",
        "poss_frac_run",
        "poss_frac_run_hyb",
        "possession_changes_in_win",
        "ball_near_frac_run",
        "A_dist_runner_ball_start_m",
        "A_dist_runner_ball_min_win_m",
        "A_dist_runner_ball_min_before_m",
        "A_dist_runner_ball_min_after_m",
        "A_runner_nearest_frac_win",
        "start_ball_distance_m",
        "min_ball_distance_m",
        "ball_x_rel_start_m",
        "ball_x_rel_end_m",
        "line_gap_start_m",
        "line_gap_end_m",
        "line_gap_min_m",
        "n_opp_ahead_start",
        "n_opp_passed",
        "n_opp_passed_lat10",
        "n_opp_passed_lat5",
        "line_retreat_m",
        "nearest_opp_retreat_delta_mps",
        "nearest_opp_sep_gain_m",
        "n_opp_retreating_15m",
        "start_goal_distance_m",
        "end_goal_distance_m",
        "end_goalLine_distance_m",
        "abs_y_end",
        "start_nearest_opponent_m",
        "min_nearest_opponent_m",
        "end_teammates_within_10m",
        "ball_alive_frac_win",
        "alive_frac_run",
    ]
    print(describe(df, num).to_string(index=False))
    for col in [
        "position",
        "third_start",
        "third_end",
        "lane_end",
        "speed_category",
        "A_runner_carrier_start",
        "runner_team_in_possession_start",
        "crossed_line",
        "beyond_line_end",
        "run_shape",
    ]:
        print(f"\n-- {col}\n{categorical(df, col).to_string()}")

    a = df["abs_angle"]
    rules = [
        ("DEF angle <= 45 (45-135 to goal line)", a <= 45),
        ("DEF angle <= 60", a <= 60),
        ("DEF angle <= 70", a <= 70),
        ("DEF distance >= 3 m", df.distance_m >= 3),
        ("DEF no ball control: not carrier at start", df.A_runner_carrier_start != True),  # noqa: E712
        ("DEF no ball control: ball_near_frac < 0.5", df.ball_near_frac_run < 0.5),
        ("DEF no ball control: ball_near_frac < 0.2", df.ball_near_frac_run < 0.2),
        ("DEF possession: poss_frac_run >= 0.5", df.poss_frac_run >= 0.5),
        ("DEF possession: team in possession at start", df.runner_team_in_possession_start == True),  # noqa: E712
        ("DEF possession hyb >= 0.5", df.poss_frac_run_hyb >= 0.5),
        (
            "DEF overcome only (n_opp_passed>=1|crossed|beyond)",
            (df.n_opp_passed >= 1) | df.crossed_line.astype(bool) | df.beyond_line_end.astype(bool),
        ),
        ("DEF overcome: n_opp_passed >= 1", df.n_opp_passed >= 1),
        (
            "DEF closer to goal line: end_goalLine < start_goalLine",
            df.end_goalLine_distance_m < df.start_goalLine_distance_m,
        ),
        ("FILTER n_opp_ahead_start >= 1", df.n_opp_ahead_start >= 1),
        ("FILTER line_gap_end_m <= 5", df.line_gap_end_m <= 5),
        ("FILTER line_gap_min_m <= 10", df.line_gap_min_m <= 10),
        ("FILTER third_start in M/A", df.third_start.isin(["M", "A"])),
        ("FILTER end_goal_distance_m <= 50", df.end_goal_distance_m <= 50),
        ("FILTER ball_x_rel_end_m >= 0 (ends ahead of ball)", df.ball_x_rel_end_m >= 0),
        ("FILTER position != IV", df.position != "IV"),
        ("FILTER duration_s <= 6", df.duration_s <= 6),
        ("FILTER possession_changes_in_win == 0", df.possession_changes_in_win == 0),
        ("FILTER alive_frac_run == 1", df.alive_frac_run >= 1),
    ]
    print(f"\n===== run level, rule added to the {label} output")
    print(rule_table(df, rules).to_string(index=False))
