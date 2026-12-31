"""Run-level evaluation: merges detected segments into events and matches the events to the annotations.

Two steps, applied in the same way to every approach:
    1. merge_events (part of the pipeline, uses no labels): kept segments of the same player (match, half, team,
       jID) are joined into one event (start of the first, end of the last segment, score = maximum) if they are
       direct neighbours or only a short dropped part lies between them. The dropped part becomes part of the event.
    2. match_events (evaluation): greedy one-to-one matching of events to annotations of the same player, highest
       IoU first. A further event on an annotation that is already matched counts as a false positive. Recall =
       matched annotations / all annotations, including runs lost in earlier stages.

gap = start_frame of the next kept segment - end_frame of the previous one. The segments are seamless (next start =
previous end + 1), so gap = 1 means direct neighbours and the dropped part is gap - 1 frames long. Main setting:
dropped part at most 0.5 s, i.e. gap <= 13. Other gaps and stricter IoU criteria form the sensitivity analysis.
"""

import os

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNOTATIONS_FILE = f"{PROJECT_ROOT}/resources/annotations/DFL-MAT-all_consolidated.csv"
EXCLUDED_HALVES = [("J03WQQ", "secondHalf")]  # no checked annotations

FPS = 25
MAX_DROPPED_S = 0.5  # longest dropped part between two kept segments
GAP_FRAMES = int(MAX_DROPPED_S * FPS) + 1  # 13, main setting
SENSITIVITY_GAPS = [None, 1, 13, 26, 51]  # no merge / direct neighbours only / dropped part <= 0.5, 1, 2 s
SENSITIVITY_MIN_IOU = [0.0, 0.3, 0.5]  # 0.0 = any overlap
KEY = ["match_id", "half", "team_ha", "jID"]


def load_annotations():
    """Reads the consolidated annotations of the evaluated halves, with a unique ann_id."""
    ann = pd.read_csv(ANNOTATIONS_FILE).rename(columns={"player_jid": "jID", "team": "team_ha"})
    for match, half in EXCLUDED_HALVES:
        ann = ann[~((ann.match_id == match) & (ann.half == half))]
    ann = ann.reset_index(drop=True)
    ann["ann_id"] = ann.index  # annotation_segment_id restarts in every half
    return ann[KEY + ["ann_id", "start_frame", "end_frame"]]


def merge_events(segments, gap=GAP_FRAMES):
    """Joins kept segments of one player that are at most ``gap`` frames apart.

    Args:
        segments: Kept segments with the columns KEY, start_frame, end_frame and score.
        gap: Largest gap that is merged; None merges nothing.

    Returns:
        One row per event with KEY, start_frame, end_frame, score (maximum) and n_segments.
    """
    seg = segments.sort_values(KEY + ["start_frame"]).reset_index(drop=True)
    if gap is None:
        new_event = np.ones(len(seg), dtype=bool)
    else:
        previous_end = seg.groupby(KEY)["end_frame"].cummax().groupby([seg[k] for k in KEY]).shift()
        new_event = (previous_end.isna() | (seg["start_frame"] - previous_end > gap)).to_numpy()
    seg["event_id"] = np.cumsum(new_event) - 1
    events = seg.groupby("event_id").agg(
        **{k: (k, "first") for k in KEY},
        start_frame=("start_frame", "min"),
        end_frame=("end_frame", "max"),
        score=("score", "max"),
        n_segments=("start_frame", "size"),
    )
    return events.reset_index()


def match_events(events, annotations, min_iou=0.0):
    """Greedy one-to-one matching; returns the number of matched events and the matched annotation ids."""
    used_events, used_ann = matched_pairs(events, annotations, min_iou)
    return len(used_events), used_ann


def matched_pairs(events, annotations, min_iou=0.0):
    """Greedy one-to-one matching of events to annotations of the same player, highest IoU first.

    Args:
        events: Output of merge_events.
        annotations: Output of load_annotations.
        min_iou: Minimum IoU of a match; 0.0 accepts any overlap.

    Returns:
        The matched event ids and the matched annotation ids.
    """
    pairs = events.merge(annotations, on=KEY, suffixes=("", "_ann"))
    inter = (
        np.minimum(pairs.end_frame, pairs.end_frame_ann) - np.maximum(pairs.start_frame, pairs.start_frame_ann)
    ).clip(lower=0)
    union = (pairs.end_frame - pairs.start_frame) + (pairs.end_frame_ann - pairs.start_frame_ann) - inter
    pairs["iou"] = inter / union
    pairs = pairs[(inter > 0) & (pairs.iou >= min_iou)].sort_values("iou", ascending=False)
    used_events, used_ann = set(), set()
    for event, ann in zip(pairs.event_id, pairs.ann_id):
        if event not in used_events and ann not in used_ann:
            used_events.add(event)
            used_ann.add(ann)
    return used_events, used_ann


def evaluate(kept_segments, annotations, gap=GAP_FRAMES, min_iou=0.0):
    """Run-level metrics of kept segments: events, TP, FP, recall, precision, median event duration."""
    events = merge_events(kept_segments, gap)
    tp, _ = match_events(events, annotations, min_iou)
    duration_s = (events.end_frame - events.start_frame) / FPS
    return dict(
        events=len(events),
        tp=tp,
        fp=len(events) - tp,
        found=tp,
        annotations=len(annotations),
        recall=tp / len(annotations),
        precision=tp / max(len(events), 1),
        median_duration_s=float(duration_s.median()),
        max_segments=int(events.n_segments.max()),
    )


def format_result(result):
    return (
        f"events={result['events']:5d} runs found={result['found']:3d}/{result['annotations']} "
        f"FN={result['annotations'] - result['found']:3d} recall={result['recall']:.3f} "
        f"precision={result['precision']:.3f}"
    )


def sensitivity(kept_segments, annotations, label):
    """evaluate for every combination of SENSITIVITY_GAPS and SENSITIVITY_MIN_IOU, one row each."""
    rows = []
    for gap in SENSITIVITY_GAPS:
        for min_iou in SENSITIVITY_MIN_IOU:
            result = evaluate(kept_segments, annotations, gap, min_iou)
            rows.append(dict(setting=label, gap_frames=gap if gap is not None else "none", min_iou=min_iou, **result))
    return rows
