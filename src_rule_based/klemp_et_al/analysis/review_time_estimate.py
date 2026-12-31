"""Approximate effort of a manual review after the pre-filter, per match and pooled; uses no labels.

Usage (environment ``xgboost``):
    python review_time_estimate.py <features of all segments (config.SEGMENT_FEATURES_FILE)>
"""

import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_tabular")
import run_level

CANDIDATES_FILE = f"{REPO_ROOT}/src_rule_based/klemp_et_al/coverIoU/runs_behind_klemp_merged_influence.csv"
OUT_FILE = f"{REPO_ROOT}/data/results/rules/analysis/review_time_estimate.csv"
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
PLAYING_MINUTES = {"J03WMX": 97.1, "J03WN1": 94.4, "J03WOH": 91.2, "J03WQQ": 46.1}  # evaluated halves
FRAMES_PER_MINUTE = 25 * 60
PAD_FRAMES = 50  # 2 s


def duration_frames(table):
    return (table.end_frame - table.start_frame + 1).sum()


def footage_minutes(events, pad):
    """Match time covered by at least one event, each extended by ``pad`` frames on both sides."""
    total = 0
    for _, half_events in events.groupby(["match_id", "half"]):
        covered_until = -(10**9)
        for start, end in sorted(zip(half_events.start_frame - pad, half_events.end_frame + pad)):
            total += max(0, end - max(start, covered_until))
            covered_until = max(covered_until, end)
    return total / FRAMES_PER_MINUTE


def summary_row(name, candidates, segments, events, minutes):
    """One output row for a match or the pooled matches."""
    row = dict(
        match=name,
        segments=len(segments),
        kept=len(candidates),
        share_segments=len(candidates) / len(segments),
        share_player_time=duration_frames(candidates) / duration_frames(segments),
        events=len(events),
        playing_min=minutes,
        all_player_min=duration_frames(segments) / FRAMES_PER_MINUTE,
    )
    for suffix, pad in [("", 0), ("_pad2", PAD_FRAMES)]:
        row["event_min" + suffix] = (duration_frames(events) + 2 * pad * len(events)) / FRAMES_PER_MINUTE
        row["footage_min" + suffix] = footage_minutes(events, pad)
    return row


candidates = pd.read_csv(CANDIDATES_FILE, low_memory=False)
segments = pd.read_csv(sys.argv[1], usecols=["match_id", "half", "start_frame", "end_frame"])
segments = segments[~((segments.match_id == "J03WQQ") & (segments.half == "secondHalf"))]
events = run_level.merge_events(candidates.assign(score=1.0))

rows = [
    summary_row(
        m,
        candidates[candidates.match_id == m],
        segments[segments.match_id == m],
        events[events.match_id == m],
        PLAYING_MINUTES[m],
    )
    for m in PLAYING_MINUTES
]
rows.append(summary_row("pooled", candidates, segments, events, sum(PLAYING_MINUTES.values())))
out = pd.DataFrame(rows).round(4)
out.to_csv(OUT_FILE, index=False)
print(out.T.to_string())
