"""Labels the segments with the matchings overlap, argmaxIoU and coverIoU from the consolidated annotations.

The segments and all other columns come from the segment tables (config.SEGMENTS_FILE); their own is_gt column is
not used. The labelling uses only the annotations and the segment times.

Usage (environment ``xgboost``):
    python relabel_gt.py verify <annotations.csv>   compare the labels from these annotations with the run data
    python relabel_gt.py write                      write the labels from the consolidated annotations into
                                                    data/results/features/<matching>/<matching>_runData_<match>.csv
Then add the labels to the feature tables with
    python src_features/features/features_all.py --labels
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_utils")
sys.path.insert(0, f"{REPO_ROOT}/src_features/features")
import config
import labels_iou
import labels_overlap

LABELS_OF = {"overlap": ("is_gt",), "argmaxIoU": config.LABEL_COLUMNS, "coverIoU": config.LABEL_COLUMNS}


def read_segments(match_id, **kwargs):
    segments = pd.read_csv(f"{config.SEGMENTS_FILE}{match_id}.csv", **kwargs)
    return segments.drop(columns=[c for c in config.LABEL_COLUMNS if c in segments])


def relabel(args):
    """Labels one match with one matching; args = (matching, match id, annotation file)."""
    matching, match_id, gt_file = args
    gt = pd.read_csv(gt_file)
    gt = gt[gt.match_id == match_id]
    segments = read_segments(match_id)
    if matching == "overlap":
        out = labels_overlap.overlap_matching(gt.reset_index(drop=True), segments)
    else:
        out, _ = labels_iou.label(segments, gt, matching)
    return matching, match_id, out


def jobs(gt_file):
    return [(m, mid, gt_file) for m in config.GT_MATCHINGS for mid in config.DEFAULT_MATCH_IDS]


if __name__ == "__main__":
    mode = sys.argv[1]
    gt_file = sys.argv[2] if mode == "verify" else config.ANNOTATIONS_FILE
    with ProcessPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(relabel, jobs(gt_file)))
    for matching, match_id, out in results:
        columns = LABELS_OF[matching]
        new = out[["runId", *columns]].fillna("").astype(str)
        run_file = f"{config.run_data_file(matching)}{match_id}.csv"
        if os.path.exists(run_file):
            current = pd.read_csv(run_file, dtype=str, keep_default_na=False)
            if current.runId.equals(new.runId):
                diff = {c: int((current[c] != new[c]).sum()) for c in columns}
            else:
                diff = "runId order differs"
        else:
            diff = "no run data yet"
        print(f"{mode} {matching} {match_id}: positives {int(out.is_gt.sum())}, label differences vs. current {diff}")
        if mode == "write":
            table = read_segments(match_id, dtype=str, keep_default_na=False)
            if not table.runId.equals(new.runId):
                raise ValueError(f"segment order of {match_id} changed during the labelling")
            table.insert(table.columns.get_loc("end_frame") + 1, "is_gt", new["is_gt"].to_numpy())
            for c in columns[1:]:
                table[c] = new[c].to_numpy()
            os.makedirs(os.path.dirname(run_file), exist_ok=True)
            table.to_csv(run_file, index=False)
