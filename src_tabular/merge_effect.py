"""Effect of merging the kept segments into events: the same kept segments without merge and with gap 13.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU python merge_effect.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROOT = REPO_ROOT
sys.path[:0] = [f"{ROOT}/src_pipeline", f"{ROOT}/src_tabular"]
import heldout_proposals as held
import run_level as rl

compare, stage2 = held.compare, held.stage2


def ensemble_kept(meta, annotations):
    """Held-out segments of the final ensemble at the inner-fold F1 threshold, with the candidate columns."""
    keys = ["outer_match", "split", "runId"]
    pred_dir = f"{ROOT}/data/results/xgBoost/final/stage2_{stage2.config.GT_MATCHING}/compare"
    scores = [
        compare.percentile_scores(pd.read_csv(os.path.join(pred_dir, f"{m}_predictions.csv"))).set_index(keys)
        for m in held.CONFIG["models"]
    ]
    ens = scores[0][["match_id", "is_gt"]].copy()
    ens["proba"] = sum(s["proba"].reindex(ens.index) for s in scores) / len(scores)
    _, _, kept = compare.apply_inner_f1_thresholds(ens.reset_index(), meta, annotations)
    return pd.concat(kept.values())[["runId", "proba"]].rename(columns={"proba": "score"}).merge(meta, on="runId")


def effect(segments, annotations, gap):
    """Run-level metrics, multiple reports of one run and the split of the FP events, for one merge gap."""
    events = rl.merge_events(segments, gap)
    m = rl.evaluate(segments, annotations, gap)
    used, _ = rl.matched_pairs(events, annotations)
    p = events.merge(annotations, on=rl.KEY, suffixes=("", "_ann"))
    inter = np.minimum(p.end_frame, p.end_frame_ann) - np.maximum(p.start_frame, p.start_frame_ann)
    union = (p.end_frame - p.start_frame) + (p.end_frame_ann - p.start_frame_ann) - inter
    p = p.assign(iou=inter / union)[inter > 0]
    extra = len(set(p.event_id) - used)
    return dict(
        events=m["events"],
        found=m["found"],
        precision=m["precision"],
        recall=m["recall"],
        f1=2 * m["tp"] / (m["events"] + m["annotations"]),
        runs_reported_more_than_once=int((p.groupby("ann_id").event_id.nunique() > 1).sum()),
        fp_overlapping_run=extra,
        fp_no_run=m["fp"] - extra,
        best_iou_median=p.groupby("ann_id").iou.max().median(),
    )


if __name__ == "__main__":
    ann = rl.load_annotations()
    meta = pd.read_csv(stage2.CANDIDATES_FILE, low_memory=False, dtype={"gt_ann": str})
    cols = ["runId", "is_gt", "start_frame", "end_frame"] + rl.KEY + [c for c in compare.LABEL_COLS if c in meta]
    meta = meta[list(dict.fromkeys(cols))]
    rows = [
        dict(method=name, gap="none" if gap is None else gap, **effect(seg, ann, gap))
        for name, seg in [("pre-filter", meta.assign(score=1.0)), ("final ensemble", ensemble_kept(meta, ann))]
        for gap in (None, rl.GAP_FRAMES)
    ]
    out = pd.DataFrame(rows).round(4)
    os.makedirs(f"{ROOT}/data/results/baselines", exist_ok=True)
    out.to_csv(f"{ROOT}/data/results/baselines/merge_effect.csv", index=False)
    print(out.to_string())
