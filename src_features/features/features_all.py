"""Builds the feature tables of all segments.

Reads the segment table of each match (config.SEGMENTS_FILE), computes all feature groups without any labels and
writes them to config.SEGMENT_FEATURES_FILE. Then it adds the labels of each matching (written by
src_utils/relabel_gt.py) and writes two tables per matching: all halves (config.all_features_file) and the
evaluated halves only (config.eval_features_file).

Kinematic quantities (velocity, acceleration, metabolic power, path lengths, opponent velocities) are computed
from Butterworth-filtered positions. Positions at single frames (start and end points, defensive line, goal
distances) use the raw positions.

Usage (environment ``discretization``):
    python features_all.py              features of all segments, then the labelled tables of all matchings
    python features_all.py --labels     only the labelled tables, from the existing segment features (after
                                        the labels have changed)
"""

import json
import sys
from pathlib import Path

import config
import numpy as np
import pandas as pd
from features_density import density_features
from features_dist import distance_features
from features_influence import calculate_influence_features
from features_possession import calculate_hybrid_possession_features, calculate_possession_features
from features_shape import calculate_shape_features
from features_speed import speed_features
from floodlight.io.dfl import read_event_data_xml, read_position_data_xml
from floodlight.models.geometry import NearestOpponentModel
from floodlight.models.kinematics import AccelerationModel, DistanceModel, VelocityModel
from floodlight.models.kinetics import MetabolicPowerModel
from floodlight.transforms.filter import butterworth_lowpass

FILTER_ORDER = config.BUTTERWORTH_FILTERS["order"]
FILTER_CUTOFF = config.BUTTERWORTH_FILTERS["wn"]


def find_match_file(prefix, match_id):
    """Returns the path of one DFL file of a match, independent of its DFL-COM id.

    Args:
        prefix: File type, e.g. ``"DFL_04_03_positions_raw_observed"``.
        match_id: DFL match id, e.g. ``"J03WMX"``.

    Raises:
        FileNotFoundError: If not exactly one file matches.
    """
    pattern = f"{prefix}_DFL-COM-*_DFL-MAT-{match_id}.xml"
    matches = list(Path(config.DATA_DIR).glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected 1 file for {pattern}, found {len(matches)}: {matches}")
    return str(matches[0])


def load_match(match_id):
    """Reads the position and event data of a match.

    Returns:
        The tuples of floodlight's ``read_position_data_xml`` and ``read_event_data_xml``.
    """
    info_file = find_match_file("DFL_02_01_matchinformation", match_id)
    positions = read_position_data_xml(find_match_file("DFL_04_03_positions_raw_observed", match_id), info_file)
    events = read_event_data_xml(find_match_file("DFL_03_02_events_raw", match_id), info_file)
    return positions, events


def get_goal_coords(pitch):
    """Returns the centre of the goal that a team attacks, per playing direction (pitch centred at 0)."""
    pitch_x = pitch.xlim[1]
    return {
        "left_to_right": (pitch_x, 0.0),
        "right_to_left": (-pitch_x, 0.0),
    }


def load_playing_directions():
    """Reads the playing directions: ``directions[match_id]["Home"][half]``."""
    with open(config.DIRECTIONS_FILE) as file:
        return json.load(file)


def smooth_positions(xy):
    return {
        half: {name: butterworth_lowpass(obj, order=FILTER_ORDER, Wn=FILTER_CUTOFF) for name, obj in xy[half].items()}
        for half in xy
    }


def _half_team_pairs(runs):
    return runs[["half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None)


def select_team_positions(runs, xy_smooth):
    return {(half, team): xy_smooth[half][team] for half, team in _half_team_pairs(runs)}


def nearest_opponent_distances(runs, xy_smooth, nearest_opponent_model):
    """Distance of every player to the nearest opponent, on the filtered positions of both teams.

    Returns:
        ``{(half, team): {team: distances, opponent: distances}}``.
    """
    distances_by_team = {}
    for half, team in _half_team_pairs(runs):
        opponent = "Away" if team == "Home" else "Home"
        nearest_opponent_model.fit(xy_smooth[half][team], xy_smooth[half][opponent])
        distances = nearest_opponent_model.distance_to_nearest_opponent()
        distances_by_team[(half, team)] = {
            team: distances[0].property.copy(),
            opponent: distances[1].property.copy(),
        }
    return distances_by_team


def ball_distances(runs, xy_smooth):
    """Distance of every player of the team to the ball per frame (frames x players), filtered positions."""
    distances_by_team = {}
    for half, team in _half_team_pairs(runs):
        player_x, player_y = xy_smooth[half][team].x, xy_smooth[half][team].y
        ball_x, ball_y = xy_smooth[half]["Ball"].x[:, 0], xy_smooth[half]["Ball"].y[:, 0]
        distances_by_team[(half, team)] = np.sqrt(
            (player_x - ball_x[:, np.newaxis]) ** 2 + (player_y - ball_y[:, np.newaxis]) ** 2
        )
    return distances_by_team


def goal_distances(runs, xy, playing_directions, goal_coords):
    """Distance of every player to the centre of the attacked goal and to its goal line (raw positions).

    Returns:
        Two dicts keyed by ``(match_id, half, team)``: distance to the goal centre and to the goal line.
    """
    goal_distance, goal_line_distance = {}, {}
    for match_id, half, team in (
        runs[["match_id", "half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        home_direction = playing_directions[match_id]["Home"][half]
        if team == "Home":
            direction = home_direction
        else:
            direction = "right_to_left" if home_direction == "left_to_right" else "left_to_right"

        goal_x, goal_y = goal_coords[direction]
        player_x, player_y = xy[half][team].x, xy[half][team].y
        goal_distance[(match_id, half, team)] = np.sqrt((player_x - goal_x) ** 2 + (player_y - goal_y) ** 2)
        goal_line_distance[(match_id, half, team)] = np.abs(player_x - goal_x)
    return goal_distance, goal_line_distance


def calculate_match_features(runs, positions, playing_directions, events):
    """Computes all features of the segments of one match.

    Args:
        runs: Segment table of the match (one row per segment).
        positions: Tuple returned by floodlight's ``read_position_data_xml``.
        playing_directions: Output of ``load_playing_directions``.
        events: Event data per half and team (first element of ``read_event_data_xml``).

    Returns:
        ``runs`` with all feature columns added.

    Raises:
        ValueError: If two feature groups return the same column.
    """
    xy, _, _, _, pitch = positions
    goal_coords = get_goal_coords(pitch)

    # The feature functions add columns to the table they get, so they work on a copy.
    runs_work = runs.copy()

    xy_smooth = smooth_positions(xy)
    team_positions = select_team_positions(runs_work, xy_smooth)
    opponent_distances = nearest_opponent_distances(runs_work, xy_smooth, NearestOpponentModel())
    distances_to_ball = ball_distances(runs_work, xy_smooth)
    goal_distance, goal_line_distance = goal_distances(runs_work, xy, playing_directions, goal_coords)

    feature_tables = [
        speed_features(runs_work, xy, team_positions, VelocityModel(), AccelerationModel(), MetabolicPowerModel()),
        distance_features(
            runs_work,
            xy,
            xy_smooth,
            team_positions,
            DistanceModel(),
            opponent_distances,
            goal_distance,
            goal_line_distance,
            distances_to_ball,
            playing_directions,
            pitch,
            goal_coords,
        ),
        density_features(runs_work, xy),
        calculate_shape_features(runs_work, xy),
        calculate_possession_features(runs_work, positions),
        calculate_hybrid_possession_features(runs_work, positions, events),
        calculate_influence_features(runs_work, xy, xy_smooth),
    ]

    columns = pd.Index([col for table in [runs, *feature_tables] for col in table.columns if col != "runId"])
    if columns.has_duplicates:
        raise ValueError(f"Columns returned more than once: {sorted(set(columns[columns.duplicated()]))}")

    features = runs
    for table in feature_tables:
        features = features.merge(table, on="runId", how="left", validate="one_to_one")
    return features


def main():
    playing_directions = load_playing_directions()

    match_features = []
    for match_id in config.DEFAULT_MATCH_IDS:
        print(f"Processing {match_id}", flush=True)
        segments = pd.read_csv(f"{config.SEGMENTS_FILE}{match_id}.csv")
        segments = segments.drop(columns=[c for c in config.LABEL_COLUMNS if c in segments])
        positions, (events, _, _) = load_match(match_id)
        match_features.append(calculate_match_features(segments, positions, playing_directions, events))

    all_matches = pd.concat(match_features, ignore_index=True)
    if not all_matches["runId"].is_unique:
        raise ValueError("runId is not unique across matches")
    Path(config.SEGMENT_FEATURES_FILE).parent.mkdir(parents=True, exist_ok=True)
    all_matches.to_csv(config.SEGMENT_FEATURES_FILE, index=False)
    print(
        f"Saved {all_matches.shape[0]} segments with {all_matches.shape[1]} columns to {config.SEGMENT_FEATURES_FILE}"
    )
    write_labelled_tables()


def write_labelled_tables():
    """Adds the labels of every matching to the segment features and writes the tables of each matching.

    The segment features are read and written as text, so the matchings differ in their labels only. is_gt follows
    end_frame, gt_ignore and gt_ann (IoU matchings) are the last columns.

    Raises:
        ValueError: If the segments of a matching differ from the segment features.
    """
    features = pd.read_csv(config.SEGMENT_FEATURES_FILE, dtype=str, keep_default_na=False)
    for matching in config.GT_MATCHINGS:
        labels = pd.concat(
            [
                pd.read_csv(f"{config.run_data_file(matching)}{match_id}.csv", dtype=str, keep_default_na=False)
                for match_id in config.DEFAULT_MATCH_IDS
            ],
            ignore_index=True,
        ).set_index("runId")
        if set(labels.index) != set(features["runId"]):
            raise ValueError(f"The segments of {matching} differ from {config.SEGMENT_FEATURES_FILE}")
        labels = labels.loc[features["runId"], [c for c in config.LABEL_COLUMNS if c in labels]]
        table = features.copy()
        table.insert(table.columns.get_loc("end_frame") + 1, "is_gt", labels["is_gt"].to_numpy())
        for column in labels.columns.drop("is_gt"):
            table[column] = labels[column].to_numpy()
        save(table, matching)


def save(table, matching):
    all_file, eval_file = config.all_features_file(matching), config.eval_features_file(matching)
    table.to_csv(all_file, index=False)
    print(f"Saved {table.shape[0]} segments with {table.shape[1]} columns to {all_file}")

    excluded = pd.Series(list(zip(table["match_id"], table["half"]))).isin(config.EXCLUDED_HALVES)
    evaluated = table[~excluded.to_numpy()]
    evaluated.to_csv(eval_file, index=False)
    print(f"Saved {evaluated.shape[0]} segments without {config.EXCLUDED_HALVES} to {eval_file}")


if __name__ == "__main__":
    if "--labels" in sys.argv:
        write_labelled_tables()
    else:
        main()
