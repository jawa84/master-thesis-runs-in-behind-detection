"""Labellings argmaxIoU and coverIoU of the segments from the consolidated annotations, over all segments.

argmaxIoU marks the segment of the same player (match, half, team, jersey number) with the highest IoU with the
annotation as positive, one per annotation. coverIoU also marks every segment that lies at least
config.COVER_MIN_INSIDE inside the annotation.

In both, a segment that overlaps an annotation but is not positive gets gt_ignore = 1. Training, thresholds and
segment counts leave it out; the run-level evaluation does not use the segment labels. gt_ann names the
annotation of a positive segment ("<match>_<half>_<annotation_segment_id>"); a segment that is positive for several
annotations takes the one with the highest IoU.

relabel_gt.py uses ``label`` to write the run data of both matchings.
"""

import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_features/features")
import config

KEY = ["match_id", "half", "team_ha", "jID"]


def label(runs, annotations, matching):
    """Labels segments with one matching.

    Args:
        runs: All segments of one or more matches.
        annotations: Annotations of the same matches.
        matching: "argmaxIoU" or "coverIoU".

    Returns:
        The segments with the columns is_gt (after end_frame), gt_ignore and gt_ann, and the ids of the
        annotations without an overlapping segment.
    """
    runs = runs.reset_index(drop=True)
    best_iou = np.zeros(len(runs))  # IoU with the annotation the segment is positive for
    is_gt = np.zeros(len(runs), dtype=int)
    touched = np.zeros(len(runs), dtype=bool)
    gt_ann = np.full(len(runs), None, dtype=object)
    groups = {k: g.index.to_numpy() for k, g in runs.groupby(KEY)}
    no_segment = []
    for a in annotations.itertuples():
        index = groups.get((a.match_id, a.half, a.team, int(a.player_jid)))
        ann_id = f"{a.match_id}_{a.half}_{a.annotation_segment_id}"
        if index is None:
            no_segment.append(ann_id)
            continue
        start, end = runs.start_frame.to_numpy()[index], runs.end_frame.to_numpy()[index]
        inter = np.maximum(0, np.minimum(end, a.end_frame) - np.maximum(start, a.start_frame))
        if inter.max() == 0:
            no_segment.append(ann_id)
            continue
        iou = inter / ((a.end_frame - a.start_frame) + (end - start) - inter)
        positive = np.zeros(len(index), dtype=bool)
        positive[np.argmax(iou)] = True
        if matching == "coverIoU":
            positive |= inter / np.maximum(end - start, 1) >= config.COVER_MIN_INSIDE
        touched[index[inter > 0]] = True
        for i in index[positive]:
            j = np.where(index == i)[0][0]
            if is_gt[i] == 0 or iou[j] > best_iou[i]:
                gt_ann[i], best_iou[i] = ann_id, iou[j]
            is_gt[i] = 1
    gt_ignore = (touched & (is_gt == 0)).astype(int)
    out = runs.drop(columns=[c for c in ("is_gt", "gt_ignore", "gt_ann") if c in runs])
    out.insert(out.columns.get_loc("end_frame") + 1, "is_gt", is_gt)
    out["gt_ignore"] = gt_ignore
    out["gt_ann"] = gt_ann
    return out, no_segment
