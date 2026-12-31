"""Shape of the trajectory of a segment: straight, diagonal or curvilinear."""

import numpy as np
import pandas as pd

MIN_FRAMES = 5
LINEARITY_THRESHOLD_M = 0.35
DIAGONAL_ANGLE_DEG = 22.5


def classify_movement(
    x: np.ndarray,
    y: np.ndarray,
    linearity_threshold: float = LINEARITY_THRESHOLD_M,
    diagonal_angle_deg: float = DIAGONAL_ANGLE_DEG,
) -> dict:
    """Classifies the trajectory of one segment.

    A trajectory is linear if the RMSE of its distances to the fitted line (first principal component) is at most
    ``linearity_threshold``. A linear trajectory is straight if its angle to the attack axis is below
    ``diagonal_angle_deg`` and diagonal otherwise. Trajectories with fewer than MIN_FRAMES valid frames or almost
    no displacement are "others".

    Args:
        x: x coordinates of the player over the segment (m).
        y: y coordinates of the player over the segment (m).
        linearity_threshold: Maximum perpendicular RMSE (m) of a linear trajectory.
        diagonal_angle_deg: Minimum angle (degrees) to the attack axis of a diagonal trajectory.

    Returns:
        Dict with run_shape, linearity_rmse_m and shape_angle_deg.
    """

    result = {
        "run_shape": "others",
        "linearity_rmse_m": np.nan,
        "shape_angle_deg": np.nan,
    }

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        return result

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < MIN_FRAMES:
        return result

    points = np.column_stack((x, y))

    dx = x[-1] - x[0]
    dy = y[-1] - y[0]

    if np.hypot(dx, dy) < 1e-3:
        return result

    # Perpendicular RMSE to the principal axis of the points.
    centred = points - points.mean(axis=0)

    _, _, vh = np.linalg.svd(centred, full_matrices=False)

    line_direction = vh[0]

    perpendicular_direction = np.array([-line_direction[1], line_direction[0]])

    perpendicular_distances = centred @ perpendicular_direction

    rmse = np.sqrt(np.mean(perpendicular_distances**2))

    result["linearity_rmse_m"] = round(float(rmse), 4)

    # Angle of the net displacement to the longitudinal axis, in [0, 90].
    angle = np.degrees(np.arctan2(abs(dy), abs(dx)))
    result["shape_angle_deg"] = round(float(angle), 2)

    if rmse > linearity_threshold:
        result["run_shape"] = "curvilinear"

    elif angle < diagonal_angle_deg:
        result["run_shape"] = "straight"

    else:
        result["run_shape"] = "diagonal"

    return result


def calculate_shape_features(runs, xy):
    """Shape features of every segment (raw positions).

    Returns:
        Table with runId, run_shape, linearity_rmse_m and shape_angle_deg.
    """
    results = []
    for _, row in runs.iterrows():
        player_xy = xy[row["half"]][row["team_ha"]]
        player = int(row["xID"])
        start_frame = int(row["start_frame"])
        end_frame = int(row["end_frame"])

        results.append(
            classify_movement(
                x=player_xy.x[start_frame : end_frame + 1, player],
                y=player_xy.y[start_frame : end_frame + 1, player],
            )
        )

    df_shape = pd.DataFrame(results, index=runs.index)
    df_shape.insert(0, "runId", runs["runId"])
    return df_shape
