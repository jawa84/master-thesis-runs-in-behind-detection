"""Pipeline step 2: the two rule sets on the segments. Uses no labels.

Usage (environment ``xgboost``):
    python step2_rules.py <match_id>

Input: data/results/pipeline/<match_id>/segments_features.csv (step 1)
Outputs (same folder): candidates.csv (output of the pre-filter, input of the models), highestprec_segments.csv
(segments kept by the standalone rules) and highestprec_events.csv (the same segments merged into events).
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src_rule_based/klemp_et_al")
sys.path.insert(0, f"{ROOT}/src_tabular")
import rules_highestprec
import rules_lowestfn
import run_level

OUT_DIR = f"{ROOT}/data/results/pipeline"
FPS = 25


def apply(rules, df):
    for name, rule in rules:
        df = rule(df)
        print(f"  {name:12s} {len(df):7d} segments", flush=True)
    return df


def to_events(segments, score_col="score"):
    """Merges the kept segments of a player into events, with readable columns."""
    seg = segments.assign(score=segments[score_col]) if score_col != "score" else segments
    events = run_level.merge_events(seg)
    info = segments.drop_duplicates(run_level.KEY)[run_level.KEY + ["team", "player", "position"]]
    events = events.merge(info, on=run_level.KEY, how="left")
    for side in ("start", "end"):
        seconds = events[f"{side}_frame"] / FPS
        events[f"{side}_time"] = (
            (seconds // 60).astype(int).astype(str) + ":" + (seconds % 60).astype(int).map("{:02d}".format)
        )
    events["duration_s"] = ((events.end_frame - events.start_frame) / FPS).round(2)
    cols = [
        "match_id",
        "half",
        "team_ha",
        "team",
        "player",
        "jID",
        "position",
        "start_frame",
        "end_frame",
        "start_time",
        "end_time",
        "duration_s",
        "n_segments",
        "score",
    ]
    return events[cols].sort_values(["half", "start_frame"]).reset_index(drop=True)


def main(match_id):
    """Applies both rule sets and writes the candidates and the proposals of the rules."""
    out_dir = os.path.join(OUT_DIR, match_id)
    df = pd.read_csv(os.path.join(out_dir, "segments_features.csv"), low_memory=False)
    print(f"{match_id}: {len(df)} segments", flush=True)
    print("lowestFN (pre-filter):")
    candidates = apply(rules_lowestfn.RULES, df)
    candidates.to_csv(os.path.join(out_dir, "candidates.csv"), index=False)
    print("highestPrec (rule-based approach on its own):")
    high = apply(rules_highestprec.RULES, df)
    high.to_csv(os.path.join(out_dir, "highestprec_segments.csv"), index=False)
    events = to_events(high.assign(score=1.0))
    events.drop(columns="score").to_csv(os.path.join(out_dir, "highestprec_events.csv"), index=False)
    print(
        f"saved {len(candidates)} candidates ({len(to_events(candidates.assign(score=1.0)))} events) and "
        f"{len(events)} highestPrec events to {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
