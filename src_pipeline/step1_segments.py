"""Pipeline step 1: raw match data to segments with features. Uses no labels.

The segments come from the discretization in src_discretization/discretisation.py with its default parameters.

Usage (environment ``discretization``):
    python step1_segments.py <match_id> [--check]
    --check (annotated matches only): compares segments and features with the tables of the evaluation.

Input: data/datasets/data_idsse (positions, match information, events) and resources/direction_idsse.json
Output: data/results/pipeline/<match_id>/segments_features.csv (one row per segment)
"""

import json
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src_features/features")
sys.path.insert(0, f"{ROOT}/src_discretization")
import config
import features_all
from discretisation import process_match

DATA_DIR = config.DATA_DIR
OUT_DIR = f"{ROOT}/data/results/pipeline"
RUN_COLUMNS = [
    "runId",
    "match_id",
    "half",
    "team_ha",
    "team",
    "player",
    "jID",
    "xID",
    "start_frame",
    "end_frame",
    "position",
    "start_timecode",
    "end_timecode",
    "x_start",
    "y_start",
    "zone_start",
    "third_start",
    "lane_start",
    "x_end",
    "y_end",
    "zone_end",
    "third_end",
    "lane_end",
    "attack_sign",
]


def segments(match_id):
    """Segments of one match with the columns of the run data."""
    with open(config.DIRECTIONS_FILE) as file:
        directions = json.load(file)
    movements, _, _ = process_match(match_id=match_id, DATA_DIR=DATA_DIR, dict_direction=directions)
    runs = movements.rename(columns={"location": "team_ha"}).copy()
    runs["runId"] = (
        runs.match_id
        + "_"
        + runs.half
        + "_"
        + runs.team_ha
        + "_"
        + runs.jID.astype(str)
        + "_"
        + runs.start_frame.astype(str)
    )
    return runs[RUN_COLUMNS].reset_index(drop=True)


def main(match_id, check):
    """Discretizes the match, computes the features and optionally compares them with the evaluation tables."""
    started = time.time()
    out_dir = os.path.join(OUT_DIR, match_id)
    os.makedirs(out_dir, exist_ok=True)
    runs = segments(match_id)
    print(f"{match_id}: {len(runs)} segments ({time.time() - started:.0f}s)", flush=True)
    if check:
        ref = pd.read_csv(f"{config.SEGMENTS_FILE}{match_id}.csv", usecols=["runId", "start_frame", "end_frame"])
        same = set(ref.runId) == set(runs.runId)
        merged = ref.merge(runs[["runId", "start_frame", "end_frame"]], on="runId", suffixes=("_ref", ""))
        print(
            f"CHECK segments: reference {len(ref)}, pipeline {len(runs)}, same runIds {same}, "
            f"same end frames {(merged.end_frame == merged.end_frame_ref).mean():.4f}",
            flush=True,
        )
    pos, (events, _, _) = features_all.load_match(match_id)
    table = features_all.calculate_match_features(runs, pos, features_all.load_playing_directions(), events)
    table.to_csv(os.path.join(out_dir, "segments_features.csv"), index=False)
    print(
        f"saved {len(table)} segments x {table.shape[1]} columns to {out_dir}/segments_features.csv "
        f"({time.time() - started:.0f}s)",
        flush=True,
    )
    if check:
        ref = pd.read_csv(config.SEGMENT_FEATURES_FILE, low_memory=False)
        ref = ref[ref.match_id == match_id].set_index("runId")
        new = table.set_index("runId").reindex(ref.index)
        cols = [c for c in ref.columns if c in new.columns and c not in ("is_gt", "gt_ignore", "gt_ann")]
        bad = {}
        for c in cols:
            a, b = ref[c], new[c]
            numeric = (
                a.dtype != bool
                and b.dtype != bool
                and pd.api.types.is_numeric_dtype(a)
                and pd.api.types.is_numeric_dtype(b)
            )
            if numeric:
                n = int((((a.astype(float) - b.astype(float)).abs() > 1e-6) | (a.isna() != b.isna())).sum())
            else:
                n = int((a.astype(str) != b.astype(str)).sum())
            if n:
                bad[c] = n
        print(f"CHECK features: {len(cols)} columns compared, columns with differing rows: {bad}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv)
