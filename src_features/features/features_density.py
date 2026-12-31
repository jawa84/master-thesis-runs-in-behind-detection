"""Density features: how many opponents and teammates surround the runner at the start and end of a segment.

All counts and distances use the raw positions of the frame; a player without valid coordinates is left out.
"""

import config
import numpy as np
from scipy.spatial.distance import cdist

RADIUS_5M = config.RADIUS_5M
RADIUS_10M = config.RADIUS_10M
RADIUS_15M = config.RADIUS_15M

SIGMA = config.SIGMA
AREA_10M = config.AREA_10M

# The count of all players within 10 m is not a feature of its own: it equals local_density_within_10m * AREA_10M.
FEATURE_NAMES = [
    "opponents_within_5m",
    "opponents_within_10m",
    "teammates_within_10m",
    "mean_opponent_distance_within_10m_m",
    "opponents_within_15m",
    "weighted_opponent_proximity",
    "local_density_within_10m",
    "distance_weighted_opponent_count_10m",
]


def compute_frame_densities(runs, xy):
    """Computes every density feature for every frame and player of the teams in the segment table.

    Args:
        runs: Segment table (only its halves and teams are used).
        xy: Raw floodlight XY objects per half and team.

    Returns:
        ``{(half, team): {feature name: array (frames, players)}}``; NaN where a value is undefined.
    """
    spatial_cache = {}

    for half, team in runs[["half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None):
        xy_team = xy[half][team]

        opposing_team = next(t for t in xy[half].keys() if t != team)
        xy_opponents = xy[half][opposing_team]

        x_team = xy_team.x
        y_team = xy_team.y

        x_opponents = xy_opponents.x
        y_opponents = xy_opponents.y

        n_frames, n_players = x_team.shape

        features = {
            name: np.full(
                (n_frames, n_players),
                np.nan,
                dtype=float,
            )
            for name in FEATURE_NAMES
        }

        for frame in range(n_frames):
            team_positions = np.column_stack(
                (
                    x_team[frame],
                    y_team[frame],
                )
            )
            opponent_positions = np.column_stack(
                (
                    x_opponents[frame],
                    y_opponents[frame],
                )
            )

            valid_team = np.isfinite(team_positions).all(axis=1)
            valid_opponents = np.isfinite(opponent_positions).all(axis=1)

            if not valid_team.any():
                continue
            d_team = cdist(
                team_positions,
                team_positions,
            )
            d_opponents = cdist(
                team_positions,
                opponent_positions,
            )

            # No distance of a player to himself and none involving missing coordinates.
            np.fill_diagonal(d_team, np.nan)
            d_team[~valid_team, :] = np.nan
            d_team[:, ~valid_team] = np.nan

            d_opponents[~valid_team, :] = np.nan
            d_opponents[:, ~valid_opponents] = np.nan

            if valid_opponents.any():
                count_5m = np.sum(
                    d_opponents < RADIUS_5M,
                    axis=1,
                )
                count_10m = np.sum(
                    d_opponents < RADIUS_10M,
                    axis=1,
                )
                count_15m = np.sum(
                    d_opponents < RADIUS_15M,
                    axis=1,
                )

                features["opponents_within_5m"][frame, valid_team] = count_5m[valid_team]
                features["opponents_within_10m"][frame, valid_team] = count_10m[valid_team]
                features["opponents_within_15m"][frame, valid_team] = count_15m[valid_team]

                # Mean distance to the opponents within 10 m; NaN if there is none.
                distances_10m = np.where(
                    d_opponents < RADIUS_10M,
                    d_opponents,
                    np.nan,
                )
                count_nearby = np.sum(
                    np.isfinite(distances_10m),
                    axis=1,
                )
                sum_nearby = np.nansum(
                    distances_10m,
                    axis=1,
                )
                mean_distance = np.full(
                    n_players,
                    np.nan,
                    dtype=float,
                )

                np.divide(
                    sum_nearby,
                    count_nearby,
                    out=mean_distance,
                    where=count_nearby > 0,
                )

                features["mean_opponent_distance_within_10m_m"][frame, valid_team] = mean_distance[valid_team]

                # Proximity of all opponents, each weighted with exp(-distance / SIGMA).
                weighted_proximity = np.nansum(
                    np.exp(-d_opponents / SIGMA),
                    axis=1,
                )
                features["weighted_opponent_proximity"][frame, valid_team] = weighted_proximity[valid_team]

                # Opponents within 10 m, each weighted linearly from 1 (at the runner) to 0 (at 10 m).
                distance_weighted = np.nansum(
                    np.where(
                        d_opponents < RADIUS_10M,
                        1.0 - d_opponents / RADIUS_10M,
                        0.0,
                    ),
                    axis=1,
                )
                features["distance_weighted_opponent_count_10m"][frame, valid_team] = distance_weighted[valid_team]

            # Teammates within 10 m; needs at least two players with valid coordinates.
            teammate_count = np.sum(
                d_team < RADIUS_10M,
                axis=1,
            )
            if valid_team.sum() > 1:
                features["teammates_within_10m"][frame, valid_team] = teammate_count[valid_team]

            # Players of both teams within 10 m per square metre.
            if valid_opponents.any() and valid_team.sum() > 1:
                all_players_count = np.sum(d_team < RADIUS_10M, axis=1) + np.sum(
                    d_opponents < RADIUS_10M,
                    axis=1,
                )

                features["local_density_within_10m"][frame, valid_team] = all_players_count[valid_team] / AREA_10M

        spatial_cache[(half, team)] = features
    return spatial_cache


def calculate_density_features(runs, xy):
    """Density features of every segment at its start and end frame.

    Args:
        runs: Segment table; the feature columns are added to it in place.
        xy: Raw floodlight XY objects per half and team.

    Returns:
        Table with runId and start_<feature> / end_<feature> for every name in FEATURE_NAMES.
    """
    spatial_cache = compute_frame_densities(runs, xy)
    start_features = {name: [] for name in FEATURE_NAMES}
    end_features = {name: [] for name in FEATURE_NAMES}

    for _, row in runs.iterrows():
        start_frame = int(row["start_frame"])
        end_frame = int(row["end_frame"])
        player = int(row["xID"])
        half = row["half"]
        team = row["team_ha"]

        features = spatial_cache[(half, team)]
        for name in FEATURE_NAMES:
            feature_matrix = features[name]

            start_value = feature_matrix[start_frame, player]
            end_value = feature_matrix[end_frame, player]

            start_features[name].append(round(float(start_value), 4) if np.isfinite(start_value) else np.nan)
            end_features[name].append(round(float(end_value), 4) if np.isfinite(end_value) else np.nan)

    for name in FEATURE_NAMES:
        runs[f"start_{name}"] = start_features[name]
        runs[f"end_{name}"] = end_features[name]

    result_columns = ["runId"]
    for name in FEATURE_NAMES:
        result_columns.extend([f"start_{name}", f"end_{name}"])

    df_density = runs[result_columns].copy()
    return df_density


def density_features(runs, xy):
    df_density = calculate_density_features(runs, xy)
    return df_density
