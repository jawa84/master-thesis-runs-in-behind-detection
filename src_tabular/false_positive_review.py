"""False-positive events of an ensemble, as a table for a manual review.

Usage (environment ``xgboost``):
    python false_positive_review.py [model ...]   (default: the ensemble of DEFAULT_MODELS)
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2, run_level = compare.stage2, compare.run_level

DEFAULT_MODELS = ["tabicl", "gnn_all"]
REVIEW_TARGET = 0.90
N_REVIEW = 150
OUTPUT_DIR = os.path.join(stage2.OUTPUT_DIR, "review")
REASONS = ["no_opponent_overcome", "no_depth", "no_pass_option", "wrong_phase", "not_a_run", "fragment", "other"]
NEAR_S = 5.0  # same-player annotation this close counts as "near"
CONCURRENT_S = 3.0  # teammate annotation overlapping within this margin counts as "concurrent"


def ensemble_predictions(models):
    """Mean percentile score of the models."""
    keys = ["outer_match", "split", "runId"]
    normalised = [
        compare.percentile_scores(pd.read_csv(os.path.join(compare.OUTPUT_DIR, f"{m}_predictions.csv"))).set_index(keys)
        for m in models
    ]
    out = normalised[0][["match_id", "is_gt"]].copy()
    out["proba"] = np.mean([n["proba"].reindex(out.index) for n in normalised], axis=0)
    return out.reset_index()


def kept_outer_segments(predictions, target):
    """Held-out segments above the threshold of each fold at the target recall."""
    kept = []
    for _, fold in predictions.groupby("outer_match"):
        threshold = stage2.threshold_for_recall_df(fold[fold.split == "inner"], target)
        test = fold[fold.split == "outer"]
        kept.append(test.loc[test.proba >= threshold, ["runId", "proba"]])
    return pd.concat(kept).rename(columns={"proba": "score"})


def timecode(half, frame):
    """Match clock mm:ss, second half starting at 45:00."""
    seconds = int(frame // run_level.FPS) + (45 * 60 if half == "secondHalf" else 0)
    return f"{seconds // 60}:{seconds % 60:02d}"


def describe(row, player_names):
    name = player_names.get((row.match_id, row.team_ha, row.jID), row.jID)
    return f"{name} ({row.jID}) {timecode(row.half, row.start_frame)}"


def context(event, annotations, used_ann, player_names):
    """Why the event might look like a run in behind: relation to the nearest annotations."""
    same_half = annotations[
        (annotations.match_id == event.match_id)
        & (annotations.half == event.half)
        & (annotations.team_ha == event.team_ha)
    ]
    same_player = same_half[same_half.jID == event.jID]
    overlap = same_player[(same_player.start_frame <= event.end_frame) & (same_player.end_frame >= event.start_frame)]
    if len(overlap):
        return "duplicate_of_found_run", "; ".join(describe(a, player_names) for a in overlap.itertuples())
    near = same_player[
        (same_player.start_frame <= event.end_frame + NEAR_S * run_level.FPS)
        & (same_player.end_frame >= event.start_frame - NEAR_S * run_level.FPS)
    ]
    if len(near):
        return "near_gt_same_player", "; ".join(describe(a, player_names) for a in near.itertuples())
    margin = CONCURRENT_S * run_level.FPS
    mates = same_half[
        (same_half.jID != event.jID)
        & (same_half.start_frame <= event.end_frame + margin)
        & (same_half.end_frame >= event.start_frame - margin)
    ]
    if len(mates):
        return "concurrent_teammate_gt", "; ".join(describe(a, player_names) for a in mates.itertuples())
    return "isolated", ""


def main(models):
    """Writes the false-positive events and the missed annotations of the ensemble of ``models``."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        usecols=[
            "runId",
            "player",
            "position",
            "peak_velocity",
            "start_frame",
            "end_frame",
            "line_gap_min_m",
            "n_opp_passed",
        ]
        + run_level.KEY,
    )
    player_key = ["match_id", "team_ha", "jID"]
    player_names = meta.drop_duplicates(player_key).set_index(player_key)["player"].to_dict()
    annotations = run_level.load_annotations()
    annotations = annotations[annotations.match_id.isin(meta.match_id.unique())]

    label_cols = [c for c in compare.LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    labels = pd.read_csv(stage2.CANDIDATES_FILE, usecols=["runId"] + label_cols, dtype={"gt_ann": str})
    predictions = compare.with_labels(ensemble_predictions(models), labels)
    kept = kept_outer_segments(predictions, REVIEW_TARGET).merge(meta, on="runId")
    events = run_level.merge_events(kept)
    used_events, used_ann = run_level.matched_pairs(events, annotations)
    name = "_".join(models)
    print(
        f"{' + '.join(models)} @ target {REVIEW_TARGET}: {len(events)} events, {len(used_events)} matched, "
        f"{len(annotations) - len(used_ann)} of {len(annotations)} annotations missed"
    )

    # Segment-level details per event.
    kept = kept.sort_values(run_level.KEY + ["start_frame"])
    details = []
    for event in events.itertuples():
        parts = kept[
            (kept.match_id == event.match_id)
            & (kept.half == event.half)
            & (kept.team_ha == event.team_ha)
            & (kept.jID == event.jID)
            & (kept.start_frame >= event.start_frame)
            & (kept.end_frame <= event.end_frame)
        ]
        details.append(
            dict(
                event_id=event.event_id,
                player=parts.player.iloc[0],
                position=parts.position.iloc[0],
                peak_velocity=parts.peak_velocity.max(),
                line_gap_min_m=parts.line_gap_min_m.min(),
                n_opp_passed=parts.n_opp_passed.max(),
                runIds=";".join(parts.runId),
            )
        )
    events = events.merge(pd.DataFrame(details), on="event_id")

    fp = events[~events.event_id.isin(used_events)].sort_values("score", ascending=False).copy()
    fp["rank_in_match"] = fp.groupby("match_id").score.rank(ascending=False, method="first").astype(int)
    fp[["context", "related_gt"]] = [context(e, annotations, used_ann, player_names) for e in fp.itertuples()]
    fp["start_timecode"] = [timecode(h, f) for h, f in zip(fp.half, fp.start_frame)]
    fp["end_timecode"] = [timecode(h, f) for h, f in zip(fp.half, fp.end_frame)]
    fp["duration_s"] = ((fp.end_frame - fp.start_frame) / run_level.FPS).round(2)
    fp[["review_is_rib", "review_reason", "review_comment"]] = ""
    columns = [
        "match_id",
        "half",
        "team_ha",
        "player",
        "jID",
        "position",
        "start_timecode",
        "end_timecode",
        "start_frame",
        "end_frame",
        "duration_s",
        "n_segments",
        "score",
        "rank_in_match",
        "peak_velocity",
        "line_gap_min_m",
        "n_opp_passed",
        "context",
        "related_gt",
        "runIds",
        "review_is_rib",
        "review_reason",
        "review_comment",
    ]
    fp[columns].head(N_REVIEW).round(3).to_csv(os.path.join(OUTPUT_DIR, f"fp_events_{name}.csv"), index=False)

    missed = annotations[~annotations.ann_id.isin(used_ann)].copy()
    missed["player"] = [player_names.get(k) for k in zip(missed.match_id, missed.team_ha, missed.jID)]
    missed["start_timecode"] = [timecode(h, f) for h, f in zip(missed.half, missed.start_frame)]
    missed["end_timecode"] = [timecode(h, f) for h, f in zip(missed.half, missed.end_frame)]
    missed.to_csv(os.path.join(OUTPUT_DIR, f"missed_runs_{name}.csv"), index=False)

    print(f"Top {min(N_REVIEW, len(fp))} of {len(fp)} FP events -> {OUTPUT_DIR}")
    print(fp.head(N_REVIEW).context.value_counts().to_string())
    print(fp.head(N_REVIEW).match_id.value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_MODELS)
