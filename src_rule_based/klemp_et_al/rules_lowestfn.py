"""Pre-filter rules (lowestFN), based on the definition of Klemp et al.

The rules keep as few segments as possible while losing as few annotated runs as possible. Their output is the
candidate set of the classifiers and of a manual review. The rules use no labels; the labels only enter the
metrics printed after each rule.

Outputs: src_rule_based/klemp_et_al/<matching>/runs_behind_klemp_merged_influence.csv (config.CANDIDATES_FILE) and
data/results/rules/lowestFN/rules_lowestFN_metrics.csv

Usage (environment ``xgboost``):
    python rules_lowestfn.py [overlap argmaxIoU coverIoU]   (default: all)
"""

import os
import sys

import rules_eval

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RULES_DIR = f"{PROJECT_ROOT}/src_rule_based/klemp_et_al"
METRICS_FILE = f"{PROJECT_ROOT}/data/results/rules/lowestFN/rules_lowestFN_metrics.csv"


def candidates_file(matching):
    return os.path.join(RULES_DIR, matching, "runs_behind_klemp_merged_influence.csv")


# --- Preprocessing (not part of the definition) ------------------------------------------


def no_goalkeeper(df):
    return df[df["position"] != "TW"]


def ball_alive(df):
    return df[df["ball_alive_start"] == 1]


# --- Speed ------------------------------------------------------------------------------
RIB_SPEED_CATEGORIES = {"running", "sprinting"}


def speed(df):
    return df[df["speed_category"].isin(RIB_SPEED_CATEGORIES)]


# --- Possession -------------------------------------------------------------------------
RIB_MIN_POSSESSION_FRAC = 0.2
RIB_MAX_BALL_NEAR_FRAC = 0.98


def possession(df):
    """The runner's team has the ball for part of the segment, and the runner does not dribble all the way."""
    return df[
        # over the whole segment, not around its start: a run can start before the team wins the ball
        (df["poss_frac_run"] >= RIB_MIN_POSSESSION_FRAC) & (df["ball_near_frac_run"] < RIB_MAX_BALL_NEAR_FRAC)
    ]


# --- Vertical run -----------------------------------------------------------------------
# Angle to the attacking direction.
RIB_MAX_ANGLE = 85
# The run ends closer to the goal line (longitudinal displacement > 0).
RIB_MIN_LONGITUDINAL_M = 2


def direction(df):
    """Forward movement: angle to the attacking direction and minimum longitudinal displacement."""
    return df[
        (df["run_angle_attack_deg"].abs() <= RIB_MAX_ANGLE)
        & (df["longitudinal_displacement_m"] > RIB_MIN_LONGITUDINAL_M)
    ]


# --- Dynamic run ------------------------------------------------------------------------
# The speed a run needs depends on how close it gets to the last defender (line_gap_min_m): fast runs may stay
# further away, slower ones only count close to the line.
FAST_MIN_PEAK_KMH = 19
FAST_MAX_LINE_GAP_M = 30
SLOW_MIN_PEAK_KMH = 17
SLOW_MAX_LINE_GAP_M = 4
MIN_BALL_X_REL_END_M = -10  # the runner ends at most this far behind the ball
MIN_DISTANCE_M = 2.5


def dynamic(df):
    """Fast run up to a large line gap or slower run close to the line; not far behind the ball; minimum distance."""
    fast = (df["peak_velocity"] >= FAST_MIN_PEAK_KMH) & (df["line_gap_min_m"] <= FAST_MAX_LINE_GAP_M)
    slow = (df["peak_velocity"] >= SLOW_MIN_PEAK_KMH) & (df["line_gap_min_m"] <= SLOW_MAX_LINE_GAP_M)
    ball = df["ball_x_rel_end_m"] >= MIN_BALL_X_REL_END_M
    distance = df["distance_m"] >= MIN_DISTANCE_M
    return df[(fast | slow) & ball & distance]


# --- Influence --------------------------------------------------------------------------
# The run overcomes at least one opponent or influences the position of one.
MIN_LINE_RETREAT_M = 2
MIN_NEAREST_RETREAT_DELTA_MPS = 1


def influence(df):
    """The runner passes an opponent or the line, or the line or the nearest opponent retreats."""
    overcome = (df["n_opp_passed"] >= 1) | df["crossed_line"] | df["beyond_line_end"]
    influenced = (df["line_retreat_m"] >= MIN_LINE_RETREAT_M) | (
        df["nearest_opp_retreat_delta_mps"] >= MIN_NEAREST_RETREAT_DELTA_MPS
    )
    return df[overcome | influenced]


# --- Density ----------------------------------------------------------------------------
# Runs in behind end with few teammates nearby.
MAX_END_TEAMMATES_10M = 2


def density(df):
    """At most MAX_END_TEAMMATES_10M teammates within 10 m at the end."""
    return df[df["end_teammates_within_10m"] <= MAX_END_TEAMMATES_10M]


RULES = [
    ("noGK", no_goalkeeper),
    ("ballAlive", ball_alive),
    ("speed", speed),
    ("possession", possession),
    ("direction", direction),
    ("dynamic", dynamic),
    ("influence", influence),
    ("density", density),
]


if __name__ == "__main__":
    rules_eval.run_all(RULES, rules_eval.parse_matchings(sys.argv[1:]), candidates_file, METRICS_FILE)
