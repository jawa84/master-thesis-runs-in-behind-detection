"""Shared constants and paths of all experiment scripts.

The ground-truth matching (``RIB_GT_MATCHING``) selects which segment labels are used. Every file that depends on
the labels (feature tables, rule candidates, model outputs, GNN graphs) exists once per matching, so exporting
the variable switches the whole chain to that matching. ``RIB_MATCH_IDS`` and ``RIB_STAGE2_OUTPUT_DIR`` override
the evaluated matches and the output folder of the classifiers.
"""

import os

import numpy as np

# ----------------------------------------------------------------------------------------------------------------
# Feature constants
# ----------------------------------------------------------------------------------------------------------------

# Upper bound (km/h) of each speed category; faster than "running" is "sprinting".
SPEED_THRESHOLDS = {
    "walking": 7,
    "jogging": 14,
    "running": 21,
}

# Minimum start speed (km/h) for relative speed changes.
MIN_START_VELOCITY = 1.0

# Butterworth low-pass filter applied to the positions before velocities and accelerations are computed.
BUTTERWORTH_FILTERS = {
    "order": 2,
    "wn": 2,
}

FRAMERATE = 25  # frames per second of the tracking data
PRE_RUN_WINDOW = 2 * FRAMERATE
PRE_RUN_WINDOW_1S = FRAMERATE
PRE_RUN_WINDOW_05S = int(0.52 * FRAMERATE)  # 13 frames; 0.5 s is not a whole number of frames at 25 fps
EARLY_RUN_WINDOW = int(0.52 * FRAMERATE)

# Possession features
POSSESSION_WINDOW = PRE_RUN_WINDOW_05S  # frames before and after the start frame of the segment
CARRIER_MAX_DIST_M = 0.5  # the runner carries the ball if at most this far from it
BALL_NEAR_M = 1.5  # the runner is close to the ball (ball_near_frac_run)

# Influence features
REACTION_RADIUS_M = 15.0  # opponents this close at the start of the run can react to it
RETREAT_DELTA_MPS = 2.0  # gain in retreat speed that counts as a reaction of an opponent

# Density features
RADIUS_5M = 5.0
RADIUS_10M = 10.0
RADIUS_15M = 15.0
SIGMA = 5.0
AREA_10M = np.pi * RADIUS_10M**2

# ----------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Public IDSSE dataset (positions, events, match information), downloaded by src_utils/download_idsse.py
DATA_DIR = f"{PROJECT_ROOT}/data/datasets/data_idsse"
# Files provided with the repository:
#   playing direction per match, team and half: directions[match_id]["Home"][half] -> "left_to_right" | "right_to_left"
#   consolidated annotations of the runs in behind in the annotated matches
DIRECTIONS_FILE = f"{PROJECT_ROOT}/resources/direction_idsse.json"
ANNOTATIONS_FILE = f"{PROJECT_ROOT}/resources/annotations/DFL-MAT-all_consolidated.csv"

# Annotated matches. J03WOY, J03WPY and J03WR9 have no annotations.
DEFAULT_MATCH_IDS = os.environ.get("RIB_MATCH_IDS", "J03WMX,J03WN1,J03WOH,J03WQQ").split(",")

# Halves without checked annotations; they are left out of ALL_FEATURES_EVAL_FILE.
EXCLUDED_HALVES = [("J03WQQ", "secondHalf")]

# Segments of the annotated matches from the discretization, one table per match: SEGMENTS_FILE + "<match_id>.csv"
# (written by src_utils/write_segments.py). A column is_gt in these tables is not used.
SEGMENTS_FILE = f"{PROJECT_ROOT}/data/results/features/segments/segments_"
# Features of all segments of all matches, without labels
SEGMENT_FEATURES_FILE = f"{PROJECT_ROOT}/data/results/features/merged/segments_allMatches_allFeatures.csv"

# ----------------------------------------------------------------------------------------------------------------
# Ground-truth matching (annotation -> discretized segments)
# ----------------------------------------------------------------------------------------------------------------
# overlap: one-to-one matching by the smallest start and end difference (src_utils/labels_overlap.py).
# argmaxIoU: best IoU over all segments of the player; coverIoU: argmaxIoU plus every segment that lies at least
# COVER_MIN_INSIDE inside the annotation (both in src_utils/labels_iou.py).

GT_MATCHINGS = ("overlap", "argmaxIoU", "coverIoU")
GT_MATCHING = os.environ.get("RIB_GT_MATCHING", "coverIoU")
if GT_MATCHING not in GT_MATCHINGS:
    raise ValueError(f"RIB_GT_MATCHING must be one of {GT_MATCHINGS}, not {GT_MATCHING!r}")
COVER_MIN_INSIDE = 0.5  # coverIoU: share of a segment inside the annotation to be positive
LABEL_COLUMNS = ("is_gt", "gt_ignore", "gt_ann")  # gt_ignore and gt_ann exist only for argmaxIoU and coverIoU

# ----------------------------------------------------------------------------------------------------------------
# Files per matching
# ----------------------------------------------------------------------------------------------------------------


def run_data_file(matching):
    """Prefix of the segment tables with the labels of a matching; append "<match_id>.csv"."""
    return f"{PROJECT_ROOT}/data/results/features/{matching}/{matching}_runData_"


def all_features_file(matching):
    return f"{PROJECT_ROOT}/data/results/features/merged/{matching}_runData_allMatches_allFeatures.csv"


def eval_features_file(matching):
    """Feature table with the labels of a matching, evaluated halves only (without EXCLUDED_HALVES)."""
    return all_features_file(matching).replace(".csv", "_matchHalfsShorten.csv")


RUN_DATA_FILE = run_data_file(GT_MATCHING)
ALL_FEATURES_FILE = all_features_file(GT_MATCHING)
ALL_FEATURES_EVAL_FILE = eval_features_file(GT_MATCHING)

RULES_OUTPUT_DIR = f"{PROJECT_ROOT}/src_rule_based/klemp_et_al/{GT_MATCHING}"
CANDIDATES_FILE = os.path.join(RULES_OUTPUT_DIR, "runs_behind_klemp_merged_influence.csv")
STAGE2_OUTPUT_DIR = os.environ.get("RIB_STAGE2_OUTPUT_DIR", f"{PROJECT_ROOT}/data/results/xgBoost/stage2_{GT_MATCHING}")

# The graphs carry the labels and exist per matching; the pretraining data and encoders have no labels.
GNN_DIR = f"{PROJECT_ROOT}/data/results/gnn"
GNN_GRAPH_DIR = f"{GNN_DIR}/{GT_MATCHING}"
