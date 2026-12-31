"""Compares the possession flag of the data provider with the event- and tracking-based possession.

Usage (environment ``discretization``):
    python src_features/validate_possession.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from floodlight.io.dfl import read_event_data_xml, read_position_data_xml
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_features/features")
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import config
import possession_events
import rules_lowestfn
from features_all import find_match_file
from features_possession import calculate_possession_features

OUT_DIR = f"{REPO_ROOT}/data/results/features/possession_validation"
SPEED_STAGE = 3  # the first three rules of the pre-filter
CHECK_DELAY_FRAMES = 5  # 0.2 s after the ball action
POSSESSION_SOURCES = {
    "dfl": None,
    "events": dict(use_events=True, use_control=False),
    "control": dict(use_events=False, use_control=True),
    "hybrid": dict(use_events=True, use_control=True),
}
AUC_COLUMNS = ["runner_team_in_possession_start", "poss_frac_run", "poss_any_run", "poss_end"]
RUN_COLUMNS = [
    "runId",
    "match_id",
    "half",
    "team_ha",
    "xID",
    "start_frame",
    "end_frame",
    "attack_sign",
    "is_gt",
    "position",
    "ball_alive_start",
    "speed_category",
]


def speed_stage(runs):
    """Applies the first SPEED_STAGE rules of the pre-filter (no labels involved)."""
    for _, rule in rules_lowestfn.RULES[:SPEED_STAGE]:
        runs = rule(runs)
    return runs


def main():
    warnings.filterwarnings("ignore")
    runs = pd.read_csv(config.ALL_FEATURES_EVAL_FILE, low_memory=False, usecols=RUN_COLUMNS)
    speed_stage_ids = set(speed_stage(runs).runId)

    agreement = {source: [0, 0] for source in POSSESSION_SOURCES}
    features = {source: [] for source in POSSESSION_SOURCES}
    for match_id in sorted(runs.match_id.unique()):
        info_file = find_match_file("DFL_02_01_matchinformation", match_id)
        xy, dfl_possession, ballstatus, teamsheets, pitch = read_position_data_xml(
            find_match_file("DFL_04_03_positions_raw_observed", match_id), info_file
        )
        events, _, _ = read_event_data_xml(find_match_file("DFL_03_02_events_raw", match_id), info_file)
        players = possession_events._player_columns(teamsheets)
        possession = {
            source: dfl_possession
            if options is None
            else possession_events.possession_from_events(
                xy, ballstatus, teamsheets, events, dfl_possession, **options
            )[0]
            for source, options in POSSESSION_SOURCES.items()
        }

        for half in xy:
            actions = possession_events._ball_actions(events[half], players)
            snapped_frames, _ = possession_events.snap_actions(xy[half], actions)
            code_of_team = {name: code for code, name in dfl_possession[half].definitions.items()}
            n_frames = len(xy[half]["Ball"].xy)
            for frame, (_, team, _) in zip(snapped_frames, actions):
                if frame is None:
                    continue
                check_frame = min(frame + CHECK_DELAY_FRAMES, n_frames - 1)
                for source in POSSESSION_SOURCES:
                    agreement[source][0] += int(
                        np.asarray(possession[source][half].code)[check_frame] == code_of_team[team]
                    )
                    agreement[source][1] += 1

        match_runs = runs[runs.match_id == match_id]
        for source in POSSESSION_SOURCES:
            positions = (xy, possession[source], ballstatus, teamsheets, pitch)
            features[source].append(calculate_possession_features(match_runs, positions).set_index("runId"))
        print(match_id, "done", flush=True)

    print("\nAgreement with the team of each ball action, 0.2 s after it (circular for events / control / hybrid):")
    for source, (agree, total) in agreement.items():
        print(f"  {source:8s} {agree / total:.3f}")

    labels = runs.set_index("runId").is_gt
    print(
        f"\nAfter the speed stage ({len(speed_stage_ids):,} segments): AUC annotated vs. rest | annotated runs lost by "
        f"poss_frac_run >= {rules_lowestfn.RIB_MIN_POSSESSION_FRAC} | segments kept"
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    for source in POSSESSION_SOURCES:
        table = pd.concat(features[source])
        table = table[table.index.isin(speed_stage_ids)]
        y = labels.loc[table.index]
        aucs = " ".join(
            f"{c}={roc_auc_score(y[table[c].notna()], table[c].dropna().astype(float)):.3f}" for c in AUC_COLUMNS
        )
        keep = table.poss_frac_run >= rules_lowestfn.RIB_MIN_POSSESSION_FRAC
        print(f"  {source:8s} {aucs} | lost {int(y[~keep].sum())} | kept {keep.sum()}")
        table.to_csv(f"{OUT_DIR}/possession_features_{source}.csv")


if __name__ == "__main__":
    main()
