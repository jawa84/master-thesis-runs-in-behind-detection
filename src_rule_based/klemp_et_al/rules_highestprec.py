"""Standalone rules (highestPrec), based on the definition of Klemp et al.

The rule-based approach on its own, without a classifier. The rules come in three groups: preprocessing (validity
of the data: no goalkeeper, ball alive), the criteria of the definition, tightened for precision, and filters
specific to runs in behind. The thresholds come from analysis/highestprec_search.py: highest run-level F1 subject
to a run-level recall of at least 0.80. The rules use no labels; the labels only enter the metrics printed after
each rule.

Outputs: data/results/rules/highestPrec/<matching>/runs_behind_klemp_highestPrec.csv and
data/results/rules/highestPrec/rules_highestPrec_metrics.csv

Usage (environment ``xgboost``):
    python rules_highestprec.py [overlap argmaxIoU coverIoU]   (default: all)
"""

import os
import sys

import rules_eval

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_DIR = f"{PROJECT_ROOT}/data/results/rules/highestPrec"
METRICS_FILE = os.path.join(OUTPUT_DIR, "rules_highestPrec_metrics.csv")


def detections_file(matching):
    return os.path.join(OUTPUT_DIR, matching, "runs_behind_klemp_highestPrec.csv")


# =========================================================================================
# Preprocessing (not part of the definition)
# =========================================================================================


def no_goalkeeper(df):
    return df[df["position"] != "TW"]


def ball_alive(df):
    return df[df["ball_alive_start"] == 1]


# =========================================================================================
# Definition
# =========================================================================================

# --- Team in possession -----------------------------------------------------------------
# Provider flag and hybrid possession (event and tracking data).
RIB_MIN_POSSESSION_FRAC = 0.2
RIB_MIN_POSSESSION_FRAC_HYB = 0.3


def possession(df):
    """The runner's team has the ball for part of the segment, by both possession sources."""
    # over the whole segment
    return df[
        (df["poss_frac_run"] >= RIB_MIN_POSSESSION_FRAC) & (df["poss_frac_run_hyb"] >= RIB_MIN_POSSESSION_FRAC_HYB)
    ]


# --- Without ball control ---------------------------------------------------------------
# At most half of the segment close to the ball.
RIB_MAX_BALL_NEAR_FRAC = 0.5


def ball_control(df):
    """The runner is close to the ball for less than RIB_MAX_BALL_NEAR_FRAC of the segment."""
    return df[df["ball_near_frac_run"] < RIB_MAX_BALL_NEAR_FRAC]


# --- Vertical run in the direction of play, end closer to the goal line -------------------
# The definition asks for 45-135 degrees to the goal line (|angle| <= 45).
RIB_MAX_ANGLE = 85
# The run ends closer to the goal line (longitudinal displacement > 0).
RIB_MIN_LONGITUDINAL_M = 2


def direction(df):
    """Forward movement: angle to the attacking direction and minimum longitudinal displacement."""
    return df[
        (df["run_angle_attack_deg"].abs() <= RIB_MAX_ANGLE)
        & (df["longitudinal_displacement_m"] > RIB_MIN_LONGITUDINAL_M)
    ]


# --- Dynamic movement (depends on the situation), distance about > 3 m ---------------------
RIB_SPEED_CATEGORIES = {"running", "sprinting"}
# Close to the last defender a short dynamic movement is enough, further away it is not.
FAST_MIN_PEAK_KMH = 19
FAST_MAX_LINE_GAP_M = 30
SLOW_MIN_PEAK_KMH = 17
SLOW_MAX_LINE_GAP_M = 4
MIN_DISTANCE_M = 2.5
MIN_PEAK_META_POWER_WKG = 57


def dynamic(df):
    """Running or sprinting; fast run up to a large line gap or slower run close to the line; minimum distance
    and peak metabolic power."""
    fast = (df["peak_velocity"] >= FAST_MIN_PEAK_KMH) & (df["line_gap_min_m"] <= FAST_MAX_LINE_GAP_M)
    slow = (df["peak_velocity"] >= SLOW_MIN_PEAK_KMH) & (df["line_gap_min_m"] <= SLOW_MAX_LINE_GAP_M)
    return df[
        df["speed_category"].isin(RIB_SPEED_CATEGORIES)
        & (fast | slow)
        & (df["distance_m"] >= MIN_DISTANCE_M)
        & (df["peak_metaPowerWkg"] >= MIN_PEAK_META_POWER_WKG)
    ]


# --- Overcome >= 1 opponent OR clearly influence one -------------------------------------
# An opponent counts as influenced only if the line retreats.
MIN_LINE_RETREAT_M = 2


def influence(df):
    """The runner passes an opponent or the line, or the line retreats by at least MIN_LINE_RETREAT_M."""
    overcome = (df["n_opp_passed"] >= 1) | df["crossed_line"] | df["beyond_line_end"]
    influenced = df["line_retreat_m"] >= MIN_LINE_RETREAT_M
    return df[overcome | influenced]


# =========================================================================================
# RiB filters (specific for runs in behind, not part of the definition)
# =========================================================================================

MIN_BALL_X_REL_END_M = -10  # the runner ends at most this far behind the ball
RIB_THIRDS_END = {"M", "A"}  # the run ends in the middle or attacking third
MAX_END_TEAMMATES_10M = 2  # runs in behind end with few teammates nearby


def ahead_of_ball(df):
    """The runner ends at most MIN_BALL_X_REL_END_M behind the ball."""
    return df[df["ball_x_rel_end_m"] >= MIN_BALL_X_REL_END_M]


def third_end(df):
    """The segment ends in the middle or attacking third."""
    return df[df["third_end"].isin(RIB_THIRDS_END)]


def teammates(df):
    """At most MAX_END_TEAMMATES_10M teammates within 10 m at the end."""
    return df[df["end_teammates_within_10m"] <= MAX_END_TEAMMATES_10M]


RULES = [
    # preprocessing
    ("noGK", no_goalkeeper),
    ("ballAlive", ball_alive),
    # definition
    ("possession", possession),
    ("ballControl", ball_control),
    ("direction", direction),
    ("dynamic", dynamic),
    ("influence", influence),
    # RiB filters
    ("aheadOfBall", ahead_of_ball),
    ("thirdEnd", third_end),
    ("teammates", teammates),
]


if __name__ == "__main__":
    rules_eval.run_all(RULES, rules_eval.parse_matchings(sys.argv[1:]), detections_file, METRICS_FILE)
