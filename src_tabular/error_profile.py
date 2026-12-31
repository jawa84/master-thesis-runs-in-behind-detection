"""Error profile of the final ensemble at its F1 threshold, held-out.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU python error_profile.py
"""

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = f"{REPO_ROOT}/src_tabular"
sys.path[:0] = [f"{REPO_ROOT}/src_pipeline", HERE]
import heldout_proposals
import run_level

_spec = importlib.util.spec_from_file_location("merge_effect", f"{HERE}/merge_effect.py")
merge_effect = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(merge_effect)
compare, stage2 = heldout_proposals.compare, heldout_proposals.stage2

PREDICTIONS_DIR = f"{REPO_ROOT}/data/results/xgBoost/final/stage2_coverIoU/compare"
OUT = f"{PREDICTIONS_DIR}/error_analysis"
NUM = [
    "duration_s",
    "peak_velocity",
    "line_gap_min_m",
    "line_gap_end_m",
    "n_opp_passed",
    "poss_frac_run_hyb",
    "ball_near_frac_run",
    "direction_angle",
    "longitudinal",
    "abs_y_end",
]
TEAMMATE_WINDOW_FRAMES = 75  # 3 s


def best_overlap(runs, segments):
    """The highest-scored segment of the same player that overlaps each run (one row per ann_id)."""
    pairs = runs.merge(segments, on=run_level.KEY, suffixes=("_run", ""))
    pairs = pairs[(pairs.start_frame <= pairs.end_frame_run) & (pairs.end_frame >= pairs.start_frame_run)]
    return pairs.sort_values("score", ascending=False).drop_duplicates("ann_id")


def share_above(values, threshold):
    return round((values > threshold).mean(), 3)


def share_true(values):
    return round(values.astype(str).str.lower().eq("true").mean(), 3)


def teammate_run_near(event, ann, window):
    """True if an annotated run of a teammate overlaps the event, extended by ``window`` frames on both sides."""
    team = ann[
        (ann.match_id == event.match_id)
        & (ann.half == event.half)
        & (ann.team_ha == event.team_ha)
        & (ann.jID != event.jID)
    ]
    return bool(((team.start_frame <= event.end_frame + window) & (team.end_frame >= event.start_frame - window)).any())


def main():
    """Writes the error profile table and its summary."""
    ann = run_level.load_annotations()
    meta = pd.read_csv(stage2.CANDIDATES_FILE, low_memory=False, dtype={"gt_ann": str})
    keys = ["outer_match", "split", "runId"]
    scores = [
        compare.percentile_scores(pd.read_csv(f"{PREDICTIONS_DIR}/{m}_predictions.csv")).set_index(keys)
        for m in heldout_proposals.CONFIG["models"]
    ]
    ens = (sum(s["proba"].reindex(scores[0].index) for s in scores) / len(scores)).reset_index()
    outer = ens[ens.split == "outer"][["runId", "proba"]].rename(columns={"proba": "score"})
    meta = meta.assign(
        duration_s=(meta.end_frame - meta.start_frame + 1) / run_level.FPS,
        abs_y_end=meta.y_end.abs(),
        direction_angle=meta["run_angle_attack_deg"],
        longitudinal=meta["longitudinal_displacement_m"],
    )
    seg = meta.merge(outer, on="runId")
    cols = list(
        dict.fromkeys(
            ["runId", "is_gt", "start_frame", "end_frame"]
            + run_level.KEY
            + [c for c in compare.LABEL_COLS if c in meta]
        )
    )
    kept = merge_effect.ensemble_kept(meta[cols], ann)
    events = run_level.merge_events(kept)
    used_events, used_ann = run_level.matched_pairs(events, ann)
    ann["ann_len_s"] = (ann.end_frame - ann.start_frame) / run_level.FPS

    runs = best_overlap(ann, seg)
    runs["group"] = np.where(runs.ann_id.isin(used_ann), "found", "missed")
    fp_events = events[~events.event_id.isin(used_events)]
    fp = fp_events.assign(ann_id=lambda d: d.event_id)[run_level.KEY + ["ann_id", "start_frame", "end_frame"]]
    fp = best_overlap(fp, seg)
    fp["group"] = "false positive"
    profile = pd.concat([runs, fp], ignore_index=True)
    profile["group"] = pd.Categorical(profile.group, ["found", "missed", "false positive"])
    by_group = profile.groupby("group", observed=True)

    lines = [
        by_group[NUM + ["score"]].median().round(2).T.to_string(),
        "n " + str(profile.group.value_counts().to_dict()),
    ]
    for col, threshold in [
        ("peak_velocity", 25),
        ("peak_velocity", 20),
        ("line_gap_min_m", 0),
        ("n_opp_passed", 0),
        ("duration_s", 2),
    ]:
        lines.append(
            f"share {col} > {threshold}: "
            + str(by_group[col].apply(lambda x, t=threshold: share_above(x, t)).to_dict())
        )
    for col in ["crossed_line", "beyond_line_end"]:
        lines.append(f"share {col}: " + str(by_group[col].apply(share_true).to_dict()))
    for col in ["position", "third_end", "match_id"]:
        lines.append(pd.crosstab(profile[col], profile.group).to_string())
    lines.append(
        "ann length median found/missed: " + str(ann.groupby(ann.ann_id.isin(used_ann)).ann_len_s.median().to_dict())
    )
    lines.append(
        "n segments overlapped, missed vs found (candidates): "
        + str(runs.groupby("group", observed=True).size().to_dict())
    )

    # Margin of the missed runs: distance of their score to the threshold of their match.
    threshold = kept.groupby("match_id").score.min()
    missed = runs[runs.group == "missed"]
    margin = missed.match_id.map(threshold) - missed.score
    lines.append(
        f"threshold per match {threshold.round(3).to_dict()}; missed: "
        f"within 0.05 {int((margin < 0.05).sum())}, 0.1 {int((margin < 0.1).sum())}, "
        f"0.2 {int((margin < 0.2).sum())}, "
        f"score<0.5 {int((missed.score < 0.5).sum())}, of {len(missed)}"
    )

    # Chance level of the teammate context: all unmatched events of the pre-filter.
    all_events = run_level.merge_events(meta.assign(score=1.0))
    all_used, _ = run_level.matched_pairs(all_events, ann)
    unmatched = all_events[~all_events.event_id.isin(all_used)]
    fp_starts = set(zip(fp_events.match_id, fp_events.half, fp_events.team_ha, fp_events.jID, fp_events.start_frame))
    rejected = unmatched[
        [
            not any(
                k[:4] == (e.match_id, e.half, e.team_ha, e.jID) and e.start_frame <= k[4] <= e.end_frame
                for k in fp_starts
            )
            for e in unmatched.itertuples()
        ]
    ]
    for name, group in [
        ("FP events", fp_events),
        ("all unmatched pre-filter events", unmatched),
        ("unmatched pre-filter events the classifier rejected", rejected),
    ]:
        share = np.mean([teammate_run_near(e, ann, TEAMMATE_WINDOW_FRAMES) for e in group.itertuples()])
        lines.append(f"teammate annotated run within 3 s: {name} {share:.3f} (n {len(group)})")

    text = "\n".join(lines)
    print(text)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/error_profile.txt", "w") as file:
        file.write(text + "\n")
    profile[run_level.KEY + ["ann_id", "group", "score", "runId"] + NUM].round(3).to_csv(
        f"{OUT}/error_profile.csv", index=False
    )


if __name__ == "__main__":
    main()
