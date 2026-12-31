"""Distance and direction features of the segments.

Covered distance, distance to the nearest opponent, to the attacked goal and to the ball, and the direction of the
movement relative to the attacking direction and to the goal. Distances are in m, angles in degrees.
"""

import numpy as np
import pandas as pd


def _round(value):
    return round(value, 3) if np.isfinite(value) else np.nan


def calculate_distance_features(runs, team_positions, distance_model):
    """Distance covered in each segment (sum of the frame-wise distances of the filtered positions).

    Returns:
        Table with runId and distance_m.
    """
    distance_cache = {}
    for half, team in runs[["half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None):
        distance_model.fit(team_positions[(half, team)], difference="central", axis=None)
        distance_cache[(half, team)] = distance_model.distance_covered().property.copy()

    rows = []
    for _, row in runs.iterrows():
        distance = distance_cache[(row["half"], row["team_ha"])]
        run_distance = distance[int(row["start_frame"]) : int(row["end_frame"]) + 1, int(row["xID"])]
        total = np.nan if np.all(np.isnan(run_distance)) else np.nansum(run_distance)
        rows.append(_round(total))
    return pd.DataFrame({"runId": runs["runId"], "distance_m": rows}, index=runs.index)


def calculate_nearest_opponent_features(runs, opponent_distances):
    """Distance of the runner to the nearest opponent: at the start, and mean, minimum and maximum over the segment.

    Returns:
        Table with runId and the nearest-opponent features.
    """
    rows = []
    for _, row in runs.iterrows():
        start_frame, end_frame, player = int(row["start_frame"]), int(row["end_frame"]), int(row["xID"])
        distance_matrix = opponent_distances[(row["half"], row["team_ha"])][row["team_ha"]]
        run_distances = distance_matrix[start_frame : end_frame + 1, player]
        if np.all(np.isnan(run_distances)):
            values = [np.nan] * 4
        else:
            values = [
                distance_matrix[start_frame, player],
                np.nanmean(run_distances),
                np.nanmin(run_distances),
                np.nanmax(run_distances),
            ]
        rows.append([_round(value) for value in values])
    columns = ["start_nearest_opponent_m", "avg_nearest_opponent_m", "min_nearest_opponent_m", "max_nearest_opponent_m"]
    table = pd.DataFrame(rows, columns=columns, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def calculate_goal_distance_features(runs, goal_distance_cache, goal_line_distance_cache):
    """Distance of the runner to the centre and to the line of the attacked goal over the segment.

    Returns:
        Table with runId and the goal-distance features.
    """
    rows = []
    for _, row in runs.iterrows():
        key = (row["match_id"], row["half"], row["team_ha"])
        frames = slice(int(row["start_frame"]), int(row["end_frame"]) + 1)
        player = int(row["xID"])
        goal = goal_distance_cache[key][frames, player]
        line = goal_line_distance_cache[key][frames, player]
        any_goal, any_line = np.any(np.isfinite(goal)), np.any(np.isfinite(line))
        values = [
            goal[0],
            goal[-1],
            np.nanmean(goal) if any_goal else np.nan,
            np.nanmin(goal) if any_goal else np.nan,
            line[0],
            line[-1],
            np.nanmin(line) if any_line else np.nan,
        ]
        rows.append([_round(value) for value in values])
    columns = [
        "start_goal_distance_m",
        "end_goal_distance_m",
        "avg_goal_distance_m",
        "min_goal_distance_m",
        "start_goalLine_distance_m",
        "end_goalLine_distance_m",
        "min_goalLine_distance_m",
    ]
    table = pd.DataFrame(rows, columns=columns, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def calculate_ball_distance(runs, ball_distance_cache):
    """Distance of the runner to the ball: at the start and end, and mean, minimum and maximum over the segment.

    Returns:
        Table with runId and the ball-distance features.
    """
    rows = []
    for _, row in runs.iterrows():
        distance_matrix = ball_distance_cache[(row["half"], row["team_ha"])]
        run_distances = distance_matrix[int(row["start_frame"]) : int(row["end_frame"]) + 1, int(row["xID"])]
        if np.all(np.isnan(run_distances)):
            values = [np.nan] * 5
        else:
            values = [
                run_distances[0],
                run_distances[-1],
                np.nanmean(run_distances),
                np.nanmin(run_distances),
                np.nanmax(run_distances),
            ]
        rows.append([_round(value) for value in values])
    columns = [
        "start_ball_distance_m",
        "end_ball_distance_m",
        "avg_ball_distance_m",
        "min_ball_distance_m",
        "max_ball_distance_m",
    ]
    table = pd.DataFrame(rows, columns=columns, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def calculate_angle(runs, xy, xy_smooth, playing_directions, pitch, goal_coords):
    """Direction features of the displacement from the start to the end of each segment.

    Args:
        runs: Segment table.
        xy: Raw floodlight XY objects per half and team.
        xy_smooth: Filtered floodlight XY objects per half and team (for the lateral path length).
        playing_directions: Playing direction per match, team and half.
        pitch: floodlight Pitch (centred at 0).
        goal_coords: Centre of the attacked goal per playing direction.

    Returns:
        Table with runId and the direction features.
    """
    pitch_x = pitch.xlim[1]
    pitch_y = pitch.ylim[1]

    rows = []
    for _, row in runs.iterrows():
        match_id = row["match_id"]
        half = row["half"]
        team = row["team_ha"]
        player = int(row["xID"])
        start_frame = int(row["start_frame"])
        end_frame = int(row["end_frame"])

        home_direction = playing_directions[match_id]["Home"][half]

        if team == "Home":
            direction = home_direction
        else:
            direction = "right_to_left" if home_direction == "left_to_right" else "left_to_right"

        direction_sign = 1 if direction == "left_to_right" else -1
        goal_x, goal_y = goal_coords[direction]

        xy_team = xy[half][team]

        x_start = xy_team.x[start_frame, player]
        y_start = xy_team.y[start_frame, player]

        x_end = xy_team.x[end_frame, player]
        y_end = xy_team.y[end_frame, player]

        dx = x_end - x_start
        dy = y_end - y_start

        # Run angle relative to the attacking direction, in (-180, 180]: 0 = straight forward, +-90 = sideways,
        # +-180 = straight backward; the sign gives the side (positive or negative y). Undefined without movement.
        if np.hypot(dx, dy) < 1e-6:
            run_angle = np.nan
        else:
            run_angle = np.degrees(np.arctan2(dy, direction_sign * dx))

        # Angle between the movement and the vector from the start position to the goal centre.
        goal_dx = goal_x - x_start
        goal_dy = goal_y - y_start

        movement_length = np.hypot(dx, dy)
        goal_vector_length = np.hypot(goal_dx, goal_dy)

        if movement_length == 0 or goal_vector_length == 0:
            goal_angle = np.nan
        else:
            dot_product = dx * goal_dx + dy * goal_dy
            cos_angle = dot_product / (movement_length * goal_vector_length)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)  # rounding errors outside [-1, 1]
            goal_angle = np.degrees(np.arccos(cos_angle))

        # Score combining the run angle and the start distance to the goal centre: cos(run angle) weighted by
        # how close the start is to the goal (0 beyond d_max, the distance from the goal centre to the halfway
        # line at a quarter of the pitch width).
        start_distance = np.hypot(goal_x - x_start, goal_y - y_start)
        d_max = np.hypot(pitch_x, (pitch_y / 2))
        run_angle_rad = np.radians(run_angle)
        dist_term = np.clip(1 - start_distance / d_max, 0, 1)
        combined_angle_distance_score = np.cos(run_angle_rad) * dist_term

        # Lateral path length from the filtered y.
        y_run = xy_smooth[half][team].y[start_frame : end_frame + 1, player]
        if len(y_run) >= 2 and np.all(np.isfinite(y_run)):
            total_lateral_distance_m = np.sum(np.abs(np.diff(y_run)))
        else:
            total_lateral_distance_m = np.nan

        lateral_displacement_sig = direction_sign * dy
        longitudinal = direction_sign * dx  # displacement towards the attacked goal

        # Steepness: lateral over forward displacement, undefined for backward movement. The steepness angle
        # covers backward movement as well.
        if longitudinal > 1e-6:
            run_steepness = abs(dy) / longitudinal
        else:
            run_steepness = np.nan
        steepness_angle = np.degrees(np.arctan2(abs(dy), longitudinal))

        values = {
            "run_angle_attack_deg": run_angle,
            "movement_to_goal_angle_deg": goal_angle,
            "angle_distance_score": combined_angle_distance_score,
            "lateral_displacement_m": dy,
            "total_lateral_displacement_m": total_lateral_distance_m,
            "lateral_displacement_signed": lateral_displacement_sig,
            "longitudinal_displacement_m": longitudinal,
            "steepness": run_steepness,
            "steepness_angle_deg": steepness_angle,
        }
        rows.append({name: _round(value) for name, value in values.items()})
    table = pd.DataFrame(rows, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def distance_features(
    runs,
    xy,
    xy_smooth,
    team_positions,
    distance_model,
    opponent_distances,
    goal_distance_cache,
    goal_line_distance_cache,
    ball_distance_cache,
    playing_directions,
    pitch,
    goal_coords,
):
    """Computes all distance and direction features.

    Returns:
        Table with runId and all features of this module.
    """
    df_dist = calculate_distance_features(runs, team_positions, distance_model)
    df_nearest_opponent = calculate_nearest_opponent_features(runs, opponent_distances)
    df_goal = calculate_goal_distance_features(runs, goal_distance_cache, goal_line_distance_cache)
    df_ball = calculate_ball_distance(runs, ball_distance_cache)
    df_angle = calculate_angle(runs, xy, xy_smooth, playing_directions, pitch, goal_coords)

    df_distance_features = df_dist
    for df_features in [df_nearest_opponent, df_goal, df_ball, df_angle]:
        df_distance_features = df_distance_features.merge(df_features, on="runId")
    return df_distance_features
