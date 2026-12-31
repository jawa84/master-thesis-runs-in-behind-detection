"""Error analysis of the final ensemble at its F1 operating point, held-out.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python error_analysis.py [review.csv]

The review sheet (error_analysis/fp_review_sample.csv) has empty columns review_is_rib, review_reason and
review_comment for a manual check. Fill in a copy of it, because every run writes the sheet again. The optional
argument is such a filled-in sheet, also from another model: its reasons and comments are shown in the column
previous_review for every event that overlaps a reviewed event of the same player.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = Path(__file__).resolve().parent
ROOT = REPO_ROOT


def _load(name, file):
    """Imports a script of this folder whose file name is not a valid module name."""
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load("compare", "compare_models.py")
review = _load("fp_review", "false_positive_review.py")
stage2, run_level = compare.stage2, compare.run_level
sys.path.insert(0, f"{ROOT}/src_pipeline")
import step5_report  # event data loading

sys.path.insert(0, f"{ROOT}/src_rule_based/klemp_et_al")
import rules_eval

MODELS = ["tabpfn", "gnn_all_pre_tuned"]
N_TOP, N_RANDOM, SEED = 15, 35, 0
LOST_RUNS = f"{ROOT}/data/results/rules/analysis/lowestfn_lost_runs.csv"
OUT = os.path.join(compare.OUTPUT_DIR, "error_analysis")
SEG_FEATURES = [
    "peak_velocity",
    "line_gap_min_m",
    "line_gap_end_m",
    "n_opp_passed",
    "crossed_line",
    "beyond_line_end",
    "line_retreat_m",
    "poss_frac_run_hyb",
    "ball_near_frac_run",
    "y_end",
    "third_end",
    "position",
    "player",
    "team",
]
REASON_CLASSES = [
    "reactive_run",
    "no_opponent_overcome",
    "runner_has_ball",
    "possession_unclear",
    "set_piece",
    "sideline_run",
    "fragment_or_timing",
    "other",
]
REACTIVE_WINDOW_S = (-3.0, 1.0)  # pass to the runner recorded this close to the run start
SIDELINE_Y_M = 30.0  # |y| at the end of the run (half the pitch width is 34 m)


def truthy(values):
    return values.astype(str).str.lower().eq("true").any()


def event_facts(event, kept):
    """Movement facts of one event from its kept segments."""
    parts = kept[
        (kept.match_id == event.match_id)
        & (kept.half == event.half)
        & (kept.team_ha == event.team_ha)
        & (kept.jID == event.jID)
        & (kept.start_frame >= event.start_frame)
        & (kept.end_frame <= event.end_frame)
    ].sort_values("start_frame")
    last = parts.iloc[-1]
    return dict(
        player=last.player,
        team=last.team,
        position=last.position,
        peak_velocity=parts.peak_velocity.max(),
        line_gap_min_m=parts.line_gap_min_m.min(),
        line_gap_end_m=last.line_gap_end_m,
        n_opp_passed=parts.n_opp_passed.max(),
        crossed_or_beyond=truthy(parts.crossed_line) or truthy(parts.beyond_line_end),
        line_retreat_m=parts.line_retreat_m.max(),
        poss_frac_run_hyb_min=parts.poss_frac_run_hyb.min(),
        ball_near_frac_run_max=parts.ball_near_frac_run.max(),
        abs_y_end=abs(last.y_end),
        third_end=last.third_end,
        runIds=";".join(parts.runId),
    )


def pass_context(event, events, persons, teams):
    """Event-data context of one event and the time of the first pass to the runner around its start."""
    ctx = step5_report.event_context(event, events, persons, teams)
    runner = persons.get((event.team, int(event.jID)))
    passes = events[(events.half == event.half) & (events.type == "Pass") & (events.recipient == runner)]
    offsets = passes.t - event.start_frame / run_level.FPS
    duration_s = (event.end_frame - event.start_frame) / run_level.FPS
    near = offsets[(offsets >= REACTIVE_WINDOW_S[0]) & (offsets <= duration_s + 2)]
    ctx["pass_offset_to_start_s"] = round(float(near.iloc[0]), 2) if len(near) else np.nan
    return ctx


def hints(row):
    """Data-based hints for the reason classes of one FP event."""
    h = []
    offset = row.pass_offset_to_start_s
    if not np.isnan(offset) and REACTIVE_WINDOW_S[0] <= offset <= REACTIVE_WINDOW_S[1]:
        h.append("reactive_run?")
    if row.n_opp_passed == 0 and not row.crossed_or_beyond:
        h.append("no_opponent_overcome?")
    if row.ball_near_frac_run_max >= 0.5:
        h.append("runner_has_ball?")
    if row.poss_frac_run_hyb_min < 0.5:
        h.append("possession_unclear?")
    if row.abs_y_end >= SIDELINE_Y_M:
        h.append("sideline_run?")
    if row.context in ("duplicate_of_found_run", "near_gt_same_player"):
        h.append("fragment_or_timing?")
    return "; ".join(h)


def previous_reviews(fp, review_file):
    """Reason and comment of an earlier manual review per FP event (empty without a review file)."""
    if review_file is None:
        return [""] * len(fp)
    old = pd.read_csv(review_file)
    # The generated sheets have the team name (error_analysis.py) or the side (false_positive_review.py).
    team = "team_ha" if "team_ha" in old else "team"
    missing = {"match_id", "half", team, "jID", "start_frame", "end_frame", "review_reason"} - set(old.columns)
    if missing:
        sys.exit(f"{review_file}: missing columns {sorted(missing)}")
    if "review_comment" not in old:
        old["review_comment"] = ""
    old["review_comment"] = old["review_comment"].fillna("")
    old = old[old.review_reason.notna() & (old.review_reason.astype(str).str.strip() != "")]
    reviews = []
    for r in fp.itertuples():
        o = old[
            (old.match_id == r.match_id)
            & (old.half == r.half)
            & (old[team] == getattr(r, team))
            & (old.jID == r.jID)
            & (old.start_frame <= r.end_frame)
            & (old.end_frame >= r.start_frame)
        ]
        reviews.append(" | ".join(f"{x.review_reason}: {x.review_comment}" for x in o.itertuples()))
    return reviews


def main(review_file=None):
    """Writes the FP tables, the review sample, the missed annotations and the summary."""
    os.makedirs(OUT, exist_ok=True)
    ann = run_level.load_annotations()
    meta_cols = ["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + ["gt_ignore", "gt_ann"] + SEG_FEATURES
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE, usecols=lambda c: c in set(meta_cols), dtype={"gt_ann": str}, low_memory=False
    )
    player_key = ["match_id", "team_ha", "jID"]
    names = meta.drop_duplicates(player_key).set_index(player_key)["player"].to_dict()

    # Final ensemble, held-out, inner-fold F1 threshold.
    ens = compare.with_labels(review.ensemble_predictions(MODELS), meta)
    result, _, kept_by_fold = compare.apply_inner_f1_thresholds(ens, meta, ann)
    thresholds = {
        m: compare.inner_f1_threshold(f[f.split == "inner"], meta, ann)[1] for m, f in ens.groupby("outer_match")
    }
    kept = (
        pd.concat(kept_by_fold.values())[["runId", "proba"]].rename(columns={"proba": "score"}).merge(meta, on="runId")
    )
    events = run_level.merge_events(kept)
    used_events, used_ann = run_level.matched_pairs(events, ann)
    print(
        f"final ensemble @ f1: {len(events)} events, {len(used_events)} TP, {len(events) - len(used_events)} FP, "
        f"{len(ann) - len(used_ann)} FN (check: P {result['precision']:.3f} R {result['recall']:.3f} "
        f"F1 {result['f1']:.3f})"
    )

    # FP events: facts, context, event data, hints.
    fp = events[~events.event_id.isin(used_events)].copy()
    fp = fp.join(pd.DataFrame([event_facts(e, kept) for e in fp.itertuples()], index=fp.index))
    fp[["context", "related_gt"]] = [review.context(e, ann, used_ann, names) for e in fp.itertuples()]
    ctx_rows = []
    for match, group in fp.groupby("match_id"):
        events_dfl, persons, teams = step5_report.load_events(match)
        ctx_rows += [
            dict(event_id=e.event_id, **pass_context(e, events_dfl, persons, teams)) for e in group.itertuples()
        ]
    fp = fp.merge(pd.DataFrame(ctx_rows), on="event_id")
    fp["start_timecode"] = [review.timecode(h, f) for h, f in zip(fp.half, fp.start_frame)]
    fp["end_timecode"] = [review.timecode(h, f) for h, f in zip(fp.half, fp.end_frame)]
    fp["duration_s"] = ((fp.end_frame - fp.start_frame) / run_level.FPS).round(2)
    fp["hints"] = [hints(r) for r in fp.itertuples()]
    fp = fp.sort_values("score", ascending=False).reset_index(drop=True)
    fp["score_rank"] = np.arange(1, len(fp) + 1)

    fp["previous_review"] = previous_reviews(fp, review_file)

    # Review sample: the N_TOP highest-scored events and N_RANDOM from the rest.
    rng = np.random.default_rng(SEED)
    rest = fp.index[N_TOP:]
    pick = list(fp.index[:N_TOP]) + sorted(rng.choice(rest, size=min(N_RANDOM, len(rest)), replace=False))
    sample = fp.loc[pick].copy()
    sample["sample"] = ["top"] * min(N_TOP, len(fp)) + ["random"] * (len(sample) - min(N_TOP, len(fp)))
    for c in ["review_is_rib", "review_reason", "review_comment"]:
        sample[c] = ""
    cols = [
        "sample",
        "score_rank",
        "match_id",
        "half",
        "team",
        "player",
        "jID",
        "position",
        "start_timecode",
        "end_timecode",
        "duration_s",
        "n_segments",
        "score",
        "context",
        "related_gt",
        "hints",
        "previous_review",
        "pass_to_runner",
        "pass_offset_to_start_s",
        "team_shot_10s",
        "offside_runner",
        "peak_velocity",
        "line_gap_min_m",
        "line_gap_end_m",
        "n_opp_passed",
        "crossed_or_beyond",
        "line_retreat_m",
        "poss_frac_run_hyb_min",
        "ball_near_frac_run_max",
        "abs_y_end",
        "third_end",
        "start_frame",
        "end_frame",
        "runIds",
        "review_is_rib",
        "review_reason",
        "review_comment",
    ]
    sample[cols].round(3).to_csv(os.path.join(OUT, "fp_review_sample.csv"), index=False)
    fp[[c for c in cols if c not in ("sample", "review_is_rib", "review_reason", "review_comment")]].round(3).to_csv(
        os.path.join(OUT, "fp_events_all.csv"), index=False
    )

    # Missed annotations: the stage that lost them.
    seg = rules_eval.load_runs("coverIoU")[["runId", "start_frame", "end_frame"] + run_level.KEY]
    scores = ens[ens.split == "outer"][["runId", "proba", "outer_match"]]
    lost = pd.read_csv(LOST_RUNS)
    rows = []
    for a in ann[~ann.ann_id.isin(used_ann)].itertuples():

        def same(df, a=a):
            """Rows of the same player that overlap the annotation."""
            return df[
                (df.match_id == a.match_id)
                & (df.half == a.half)
                & (df.team_ha == a.team_ha)
                & (df.jID == a.jID)
                & (df.start_frame <= a.end_frame)
                & (df.end_frame >= a.start_frame)
            ]

        overl_seg, overl_cand, overl_kept = same(seg), same(meta), same(events)
        detail = ""
        if len(overl_seg) == 0:
            stage = "no segment (set-piece blackout)"
        elif len(overl_cand) == 0:
            stage = "pre-filter rules"
            f = lost[
                (lost.match_id == a.match_id)
                & (lost.half == a.half)
                & (lost.jID == a.jID)
                & lost.runId.isin(overl_seg.runId)
            ]
            detail = " || ".join(sorted(set(f.failed_conditions.dropna())))
        elif len(overl_kept) == 0:
            stage = "classifier (score below threshold)"
            best = scores[scores.runId.isin(overl_cand.runId)].proba.max()
            detail = f"best candidate score {best:.3f}, threshold {thresholds[a.match_id]:.3f}"
        else:
            stage = "matching (overlapping event matched to another annotation)"
        rows.append(
            dict(
                match_id=a.match_id,
                half=a.half,
                team_ha=a.team_ha,
                jID=a.jID,
                player=names.get((a.match_id, a.team_ha, a.jID)),
                start_timecode=review.timecode(a.half, a.start_frame),
                end_timecode=review.timecode(a.half, a.end_frame),
                duration_s=round((a.end_frame - a.start_frame) / run_level.FPS, 2),
                lost_at=stage,
                detail=detail,
                candidate_segments=len(overl_cand),
                start_frame=a.start_frame,
                end_frame=a.end_frame,
            )
        )
    missed = pd.DataFrame(rows)
    missed.to_csv(os.path.join(OUT, "missed_runs.csv"), index=False)

    def counts(series):
        c = series.value_counts()
        return "\n".join(f"    {k}: {v} ({v / len(series):.0%})" for k, v in c.items())

    lines = [
        f"Error analysis, final ensemble ({' + '.join(MODELS)}) at the F1 point, held-out, run level",
        f"  {len(events)} detected runs: {len(used_events)} TP, {len(fp)} FP; {len(missed)} of {len(ann)} "
        "annotations missed",
        "",
        f"FP by relation to the annotations (all {len(fp)}):",
        counts(fp.context),
        "",
        f"FP data-based hints (all {len(fp)}; several per event, to be confirmed on video):",
    ]
    flat = pd.Series([h for x in fp.hints for h in x.split("; ") if h])
    lines += [f"    {k}: {v} ({v / len(fp):.0%})" for k, v in flat.value_counts().items()]
    lines += [
        f"    no hint: {(fp.hints == '').sum()}",
        "",
        f"FN by stage (all {len(missed)}):",
        counts(missed.lost_at),
        "",
        f"Review sample: {len(sample)} events ({min(N_TOP, len(fp))} top-ranked + "
        f"{len(sample) - min(N_TOP, len(fp))} random), "
        f"{(sample.previous_review != '').sum()} with an earlier review carried over",
        f"Reason classes for review_reason: {', '.join(REASON_CLASSES)}",
    ]
    text = "\n".join(lines)
    print(text)
    Path(OUT, "summary.txt").write_text(text + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:2])
