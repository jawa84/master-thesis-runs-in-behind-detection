"""Pipeline step 5: plausibility report and review sheet for the proposals of a match. Uses no labels.

The reference is the set of candidates of the four annotated matches (the training data of the models); only their
feature columns are read. Its summary (columns, medians, quantiles, missing shares, candidates per match) is saved
on the first run in models/reference_summary.json and reused. Delete the file after a change of the features or
rules.

Usage (environment ``xgboost``):
    python step5_report.py <match_id> [--point f1] [--top 30]

Outputs (data/results/pipeline/<match_id>/): plausibility.txt (checks of the data, the rules and the proposals
against the reference) and review_<point>.csv (one row per proposal, sorted by score, with time, player, movement
relative to the defensive line, possession and the events around it).
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step2_rules import FPS, OUT_DIR, ROOT

DATA_DIR = f"{ROOT}/data/datasets/data_idsse"
REFERENCE = f"{ROOT}/src_rule_based/klemp_et_al/coverIoU/runs_behind_klemp_merged_influence.csv"
REFERENCE_SUMMARY = os.path.join(OUT_DIR, "models", "reference_summary.json")
LABEL_COLS = ["is_gt", "gt_ignore", "gt_ann"]
PASS_WINDOW_S = (-1.0, 2.0)  # pass to the runner from 1 s before the start to 2 s after the end of the run
SHOT_WINDOW_S = 10.0  # shot of the runner's team up to 10 s after the end of the run
DRIFT_FEATURES = [
    "duration_s",
    "distance_m",
    "peak_velocity",
    "start_goal_distance_m",
    "end_goal_distance_m",
    "line_gap_start_m",
    "line_gap_end_m",
    "n_opp_passed",
    "longitudinal_displacement_m",
    "start_nearest_opponent_m",
    "poss_frac_run_hyb",
    "ball_x_rel_start_m",
]


def fmt_time(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def find(prefix, match_id):
    return next(os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.startswith(prefix) and match_id in f)


def load_events(match_id):
    """Events of a match as rows (half, seconds since the kick-off of the half, type, team, player, recipient, ...).

    Returns:
        The events, the person id per (team, shirt number) and the team id per team name.
    """
    info = ET.parse(find("DFL_02_01_matchinformation", match_id)).getroot()
    persons = {
        (t.get("TeamName"), int(p.get("ShirtNumber"))): p.get("PersonId")
        for t in info.iter("Team")
        for p in t.iter("Player")
    }
    teams = {t.get("TeamName"): t.get("TeamId") for t in info.iter("Team")}
    rows, kickoff = [], {}
    for event in ET.parse(find("DFL_03_02_events_raw", match_id)).getroot().iter("Event"):
        time = datetime.fromisoformat(event.get("EventTime"))
        for child in event:
            if child.tag == "KickOff" and child.get("GameSection") not in kickoff:
                kickoff[child.get("GameSection")] = time
            play = child if child.tag == "Play" else child.find("Play")
            shot = child if child.tag == "ShotAtGoal" else None
            node = play if play is not None else child
            is_pass = play is not None and play.find("Pass") is not None
            rows.append(
                dict(
                    time=time,
                    type="Pass" if is_pass else child.tag,
                    team=node.get("Team"),
                    player=node.get("Player"),
                    recipient=node.get("Recipient"),
                    evaluation=node.get("Evaluation"),
                    xg=float(shot.get("xG")) if shot is not None and shot.get("xG") else np.nan,
                    goal=shot is not None and shot.find("SuccessfulShot") is not None,
                )
            )
    events = pd.DataFrame(rows)
    second = kickoff["secondHalf"]
    events["half"] = np.where(events.time >= second, "secondHalf", "firstHalf")
    events["t"] = [
        (t - (second if h == "secondHalf" else kickoff["firstHalf"])).total_seconds()
        for t, h in zip(events.time, events.half)
    ]
    return events, persons, teams


def event_context(proposal, events, persons, teams):
    """Event-data context of one proposal: pass to the runner, shot of the team, offside of the runner."""
    runner = persons.get((proposal.team, int(proposal.jID)))
    team = teams.get(proposal.team)
    start, end = proposal.start_frame / FPS, proposal.end_frame / FPS
    ev = events[events.half == proposal.half]
    passes = ev[
        (ev.type == "Pass")
        & (ev.recipient == runner)
        & (ev.t >= start + PASS_WINDOW_S[0])
        & (ev.t <= end + PASS_WINDOW_S[1])
    ]
    shots = ev[(ev.type == "ShotAtGoal") & (ev.team == team) & (ev.t >= start) & (ev.t <= end + SHOT_WINDOW_S)]
    offside = ev[(ev.type == "Offside") & (ev.player == runner) & (ev.t >= start) & (ev.t <= end + 5)]
    return dict(
        pass_to_runner=len(passes) > 0,
        pass_to_runner_ok=bool((passes.evaluation == "successfullyCompleted").any()),
        pass_to_runner_at=", ".join(fmt_time(t) for t in passes.t),
        team_shot_10s=len(shots) > 0,
        runner_shot=bool((shots.player == runner).any()),
        shot_xg=round(shots.xg.max(), 3) if len(shots) else np.nan,
        goal=bool(shots.goal.any()),
        offside_runner=len(offside) > 0,
    )


def proposal_facts(proposal, segments):
    """Movement facts of one proposal from its kept segments (the first gives the start, the last the end)."""
    seg = segments[
        (segments.half == proposal.half)
        & (segments.jID == proposal.jID)
        & (segments.team == proposal.team)
        & (segments.start_frame >= proposal.start_frame)
        & (segments.end_frame <= proposal.end_frame)
    ]
    seg = seg.sort_values("start_frame")
    first, last = seg.iloc[0], seg.iloc[-1]
    return dict(
        distance_m=round(seg.distance_m.sum(), 1),
        peak_velocity=round(seg.peak_velocity.max(), 1),
        goal_dist_start_m=round(first.start_goal_distance_m, 1),
        goal_dist_end_m=round(last.end_goal_distance_m, 1),
        line_gap_start_m=round(first.line_gap_start_m, 1),
        line_gap_end_m=round(last.line_gap_end_m, 1),
        crossed_line=bool(seg.crossed_line.astype(bool).any()),
        beyond_line_end=bool(last.beyond_line_end),
        n_opp_passed=int(seg.n_opp_passed.max()),
        team_in_possession_start=bool(first.runner_team_in_possession_start_hyb),
        poss_frac_run=round(seg.poss_frac_run_hyb.mean(), 2),
        ball_x_rel_start_m=round(first.ball_x_rel_start_m, 1),
        ball_carrier_start=bool(first.A_runner_carrier_start_hyb),  # True: a dribble
        min_ball_distance_m=round(seg.min_ball_distance_m.min(), 1),
    )


def overlaps(proposal, other):
    """True if an event of the same player in ``other`` overlaps the proposal."""
    return bool(
        (
            (other.half == proposal.half)
            & (other.jID == proposal.jID)
            & (other.team == proposal.team)
            & (other.start_frame <= proposal.end_frame)
            & (other.end_frame >= proposal.start_frame)
        ).any()
    )


def reference_summary():
    """Summary of the training candidates for the checks, without labels; computed once, then loaded."""
    if os.path.exists(REFERENCE_SUMMARY):
        with open(REFERENCE_SUMMARY) as file:
            return json.load(file)
    reference = pd.read_csv(REFERENCE, low_memory=False)
    reference = reference.drop(columns=[c for c in LABEL_COLS if c in reference])
    drift = {}
    for col in DRIFT_FEATURES:
        r = reference[col].astype(float)
        lo, hi = r.quantile([0.01, 0.99])
        drift[col] = dict(median=float(r.median()), missing=float(r.isna().mean()), q01=float(lo), q99=float(hi))
    summary = dict(
        columns=list(reference.columns),
        drift=drift,
        candidates_per_match={m: int(n) for m, n in reference.groupby("match_id").size().items()},
    )
    os.makedirs(os.path.dirname(REFERENCE_SUMMARY), exist_ok=True)
    with open(REFERENCE_SUMMARY, "w") as file:
        json.dump(summary, file, indent=1)
    return summary


def main(match_id, point, top):
    """Writes the review sheet and the plausibility report of one operating point."""
    out_dir = os.path.join(OUT_DIR, match_id)
    segments = pd.read_csv(os.path.join(out_dir, "segments_features.csv"), low_memory=False)
    candidates = pd.read_csv(os.path.join(out_dir, "candidates_scored.csv"), low_memory=False)
    proposals = pd.read_csv(os.path.join(out_dir, f"rib_proposals_{point}.csv"))
    highprec = pd.read_csv(os.path.join(out_dir, "highestprec_events.csv"))
    reference = reference_summary()
    lines = [f"Plausibility report {match_id} (label-free), operating point '{point}'", ""]

    # 1. Data
    ref_cols = set(reference["columns"]) - {"score"}
    missing_cols = sorted(ref_cols - set(segments.columns))
    lines += [
        "DATA",
        f"  segments: {len(segments)}; feature columns missing compared with the training data: "
        f"{missing_cols or 'none'}",
    ]
    drift = []
    for col in DRIFT_FEATURES:
        r, n = reference["drift"][col], candidates[col].astype(float)
        drift.append(
            dict(
                feature=col,
                ref_median=r["median"],
                new_median=n.median(),
                ref_missing=r["missing"],
                new_missing=n.isna().mean(),
                new_outside_ref_1_99=((n < r["q01"]) | (n > r["q99"])).mean(),
            )
        )
    drift = pd.DataFrame(drift).round(3)
    lines += [
        "  candidates vs training candidates (4 annotated matches): median, missing share, share outside the "
        "training 1-99 % range (expected ~0.02)",
        "  " + drift.to_string(index=False).replace("\n", "\n  "),
    ]
    flagged = drift[(drift.new_outside_ref_1_99 > 0.06) | ((drift.new_missing - drift.ref_missing).abs() > 0.10)]
    lines += [f"  drift flags: {', '.join(flagged.feature) if len(flagged) else 'none'}", ""]

    # 2. Rules
    per_match = pd.Series(reference["candidates_per_match"])
    lines += [
        "RULES",
        f"  lowestFN candidates: {len(candidates)} segments (training matches: "
        f"{', '.join(f'{m} {n}' for m, n in per_match.items())}; mean {per_match.mean():.0f})",
        f"  highestPrec proposals: {len(highprec)} runs",
        "",
    ]

    # 3. Proposals
    events, persons, teams = load_events(match_id)
    facts = pd.DataFrame([proposal_facts(p, candidates) for p in proposals.itertuples()])
    context = pd.DataFrame([event_context(p, events, persons, teams) for p in proposals.itertuples()])
    review = pd.concat([proposals.reset_index(drop=True), facts, context], axis=1)
    review["also_highestPrec"] = [overlaps(p, highprec) for p in proposals.itertuples()]
    review["goal_dist_gain_m"] = (review.goal_dist_start_m - review.goal_dist_end_m).round(1)
    review = review.sort_values("score", ascending=False).reset_index(drop=True)
    review.insert(0, "rank", np.arange(1, len(review) + 1))
    review["video_verdict"] = ""  # empty column for a manual check: RiB / no RiB / unsure and a comment
    cols = [
        "rank",
        "score",
        "half",
        "start_time",
        "end_time",
        "team",
        "player",
        "position",
        "duration_s",
        "distance_m",
        "peak_velocity",
        "goal_dist_start_m",
        "goal_dist_end_m",
        "goal_dist_gain_m",
        "line_gap_start_m",
        "line_gap_end_m",
        "crossed_line",
        "beyond_line_end",
        "n_opp_passed",
        "team_in_possession_start",
        "poss_frac_run",
        "ball_x_rel_start_m",
        "ball_carrier_start",
        "min_ball_distance_m",
        "also_highestPrec",
        "pass_to_runner",
        "pass_to_runner_ok",
        "pass_to_runner_at",
        "runner_shot",
        "team_shot_10s",
        "shot_xg",
        "goal",
        "offside_runner",
        "start_frame",
        "end_frame",
        "jID",
        "video_verdict",
    ]
    review[cols].to_csv(os.path.join(out_dir, f"review_{point}.csv"), index=False)

    def share(mask):
        return f"{int(mask.sum())}/{len(mask)} ({mask.mean():.0%})"

    top_columns = [
        "rank",
        "score",
        "half",
        "start_time",
        "player",
        "position",
        "goal_dist_gain_m",
        "line_gap_end_m",
        "crossed_line",
        "team_in_possession_start",
        "pass_to_runner",
        "team_shot_10s",
        "also_highestPrec",
    ]
    lines += [
        f"PROPOSALS ({len(review)} runs in behind at '{point}')",
        f"  teams: {review.team.value_counts().to_dict()}",
        f"  halves: {review.half.value_counts().to_dict()}",
        f"  duration median {review.duration_s.median():.1f} s; "
        f"positions {review.position.value_counts().head(6).to_dict()}",
        f"  also proposed by highestPrec: {share(review.also_highestPrec)}",
        "  typical run-in-behind signs (data, not a verdict):",
        f"    team in possession at the start: {share(review.team_in_possession_start)}",
        f"    gets closer to the goal (gain > 0): {share(review.goal_dist_gain_m > 0)}",
        f"    crosses the defensive line or ends beyond it: {share(review.crossed_line | review.beyond_line_end)}",
        f"    runner is NOT the ball carrier at the start (no dribble): {share(~review.ball_carrier_start)}",
        f"    receives a pass in or right after the run: {share(review.pass_to_runner)}"
        f" (completed {int(review.pass_to_runner_ok.sum())})",
        f"    team shot within {SHOT_WINDOW_S:.0f} s: {share(review.team_shot_10s)}; "
        f"offside called on the runner: {int(review.offside_runner.sum())}",
        "",
        f"TOP {top} (review sheet: review_{point}.csv; fill in video_verdict during the video check)",
        "  " + review[top_columns].head(top).round(3).to_string(index=False).replace("\n", "\n  "),
    ]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "plausibility.txt"), "w") as file:
        file.write(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("match_id")
    parser.add_argument("--point", default="f1")
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    main(args.match_id, args.point, args.top)
