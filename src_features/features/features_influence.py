"""Defensive-line and opponent-reaction features: does the run overcome or influence an opponent?

Positions are in attacking coordinates, X = attack_sign * x; a larger X is closer to the goal that the runner
attacks. Positions (line, gaps, opponents ahead or passed, distances) use the raw tracking data, velocities the
filtered positions.

The line is the second-deepest opponent per frame, a proxy for the last outfield defender. The line gap is line X
minus runner X (<= 0: the runner is beyond the line). Retreat is the speed of an opponent towards their own goal
along the attacking axis, compared with their movement in the second before the segment starts (baseline).
"""

import warnings

import config
import numpy as np
import pandas as pd

BASELINE_FRAMES = config.PRE_RUN_WINDOW_1S
FRAMERATE = config.FRAMERATE
REACTION_RADIUS_M = config.REACTION_RADIUS_M
RETREAT_DELTA_MPS = config.RETREAT_DELTA_MPS


def _empty_features(run_id):
    return dict(runId=run_id, **{name: np.nan for name in FEATURE_NAMES})


def _mean_velocity(x, y, from_frame, to_frame):
    duration_s = max((to_frame - from_frame) / FRAMERATE, 1e-6)
    return np.array([x[to_frame] - x[from_frame], y[to_frame] - y[from_frame]]) / duration_s


def _line_per_frame(opponent_x):
    """X of the second-deepest opponent per frame; NaN if fewer than two opponents have data."""
    filled = np.where(np.isfinite(opponent_x), opponent_x, -np.inf)
    line = np.sort(filled, axis=1)[:, -2]
    return np.where(np.isinf(line), np.nan, line)


def _run_features(run, x_team, y_team, x_opp, y_opp, smooth):
    """Influence features of one segment.

    Args:
        run: Segment (row of the segment table).
        x_team, y_team, x_opp, y_opp: Raw positions of the runner's team and the opponents (attacking coordinates).
        smooth: The same four arrays from the filtered positions, used for every velocity.

    Returns:
        Dict with runId and FEATURE_NAMES.
    """
    smooth_x_team, smooth_y_team, smooth_x_opp, smooth_y_opp = smooth
    start, end, player = int(run.start_frame), int(run.end_frame), int(run.xID)
    runner_x, runner_y = x_team[start : end + 1, player], y_team[start : end + 1, player]
    opp_x, opp_y = x_opp[start : end + 1], y_opp[start : end + 1]
    duration_s = max((end - start) / FRAMERATE, 1e-6)

    opp_on_pitch = np.isfinite(opp_x[0])
    if not opp_on_pitch.any() or np.isnan(runner_x).all():
        return _empty_features(run.runId)

    # Defensive line
    line = _line_per_frame(opp_x)
    gap = line - runner_x

    # Opponents ahead of the runner at the start and behind the runner at the end
    ahead_at_start = opp_on_pitch & (opp_x[0] > runner_x[0])
    passed = ahead_at_start & (opp_x[-1] < runner_x[-1])
    mean_lateral_m = np.nanmean(np.abs(opp_y - runner_y[:, None]), axis=0)

    # Reaction of the nearest opponent at the start
    dist_at_start_m = np.hypot(opp_x[0] - runner_x[0], opp_y[0] - runner_y[0])
    nearest = int(np.nanargmin(dist_at_start_m))
    baseline_start = max(start - BASELINE_FRAMES, 0)

    near_x, near_y = smooth_x_opp[:, nearest], smooth_y_opp[:, nearest]
    near_v_pre = _mean_velocity(near_x, near_y, baseline_start, start)
    near_v_run = _mean_velocity(near_x, near_y, start, end)

    runner_v = _mean_velocity(smooth_x_team[:, player], smooth_y_team[:, player], start, end)
    speed_product = np.linalg.norm(runner_v) * np.linalg.norm(near_v_run)
    near_dist_m = np.hypot(opp_x[:, nearest] - runner_x, opp_y[:, nearest] - runner_y)

    # Reaction of every opponent within REACTION_RADIUS_M at the start
    delta_v = []
    retreat_delta = []
    for opponent in np.where(dist_at_start_m <= REACTION_RADIUS_M)[0]:
        v_pre = _mean_velocity(smooth_x_opp[:, opponent], smooth_y_opp[:, opponent], baseline_start, start)
        v_run = _mean_velocity(smooth_x_opp[:, opponent], smooth_y_opp[:, opponent], start, end)
        if np.isfinite(v_pre).all() and np.isfinite(v_run).all():
            delta_v.append(np.hypot(*(v_run - v_pre)))
            retreat_delta.append(v_run[0] - v_pre[0])

    return dict(
        runId=run.runId,
        line_gap_start_m=gap[0],
        line_gap_end_m=gap[-1],
        line_gap_min_m=np.nanmin(gap) if np.isfinite(gap).any() else np.nan,
        crossed_line=bool(gap[0] > 0 and np.nanmin(gap) <= 0),
        beyond_line_end=bool(gap[-1] <= 0),
        line_retreat_m=line[-1] - line[0],
        line_retreat_mps=(line[-1] - line[0]) / duration_s,
        n_opp_ahead_start=int(ahead_at_start.sum()),
        n_opp_passed=int(passed.sum()),
        n_opp_passed_lat10=int((passed & (mean_lateral_m <= 10)).sum()),
        n_opp_passed_lat5=int((passed & (mean_lateral_m <= 5)).sum()),
        nearest_opp_delta_v_mps=np.hypot(*(near_v_run - near_v_pre)),
        nearest_opp_retreat_mps=near_v_run[0],
        nearest_opp_retreat_delta_mps=near_v_run[0] - near_v_pre[0],
        nearest_opp_cos_runner=np.dot(runner_v, near_v_run) / (speed_product + 1e-6),
        nearest_opp_sep_gain_m=near_dist_m[-1] - near_dist_m[0],
        max_opp_delta_v_15m_mps=max(delta_v) if delta_v else np.nan,
        mean_opp_delta_v_15m_mps=float(np.mean(delta_v)) if delta_v else np.nan,
        max_opp_retreat_delta_15m_mps=max(retreat_delta) if retreat_delta else np.nan,
        n_opp_retreating_15m=int(np.sum(np.array(retreat_delta) > RETREAT_DELTA_MPS)),
    )


FEATURE_NAMES = [
    "line_gap_start_m",
    "line_gap_end_m",
    "line_gap_min_m",
    "crossed_line",
    "beyond_line_end",
    "line_retreat_m",
    "line_retreat_mps",
    "n_opp_ahead_start",
    "n_opp_passed",
    "n_opp_passed_lat10",
    "n_opp_passed_lat5",
    "nearest_opp_delta_v_mps",
    "nearest_opp_retreat_mps",
    "nearest_opp_retreat_delta_mps",
    "nearest_opp_cos_runner",
    "nearest_opp_sep_gain_m",
    "max_opp_delta_v_15m_mps",
    "mean_opp_delta_v_15m_mps",
    "max_opp_retreat_delta_15m_mps",
    "n_opp_retreating_15m",
]


def _attacking_coords(xy, half, team, attack_sign):
    """Positions of the team and its opponents in attacking coordinates."""
    opposing_team = "Away" if team == "Home" else "Home"
    return (
        attack_sign * xy[half][team].x,
        xy[half][team].y,
        attack_sign * xy[half][opposing_team].x,
        xy[half][opposing_team].y,
    )


def calculate_influence_features(runs, xy, xy_smooth):
    """Line and opponent-reaction features of the segments of one match.

    Args:
        runs: Segments with the columns runId, half, team_ha, xID, start_frame, end_frame and attack_sign.
        xy: Raw floodlight XY objects per half and team.
        xy_smooth: The same after the Butterworth filter (features_all.smooth_positions).

    Returns:
        Table with runId and FEATURE_NAMES.
    """
    feature_rows = []
    # Substituted players have no data for part of a half, which np.nanmean warns about for every segment.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for (half, team, attack_sign), team_runs in runs.groupby(["half", "team_ha", "attack_sign"]):
            raw = _attacking_coords(xy, half, team, attack_sign)
            smooth = _attacking_coords(xy_smooth, half, team, attack_sign)
            for run in team_runs.itertuples():
                feature_rows.append(_run_features(run, *raw, smooth))

    return pd.DataFrame(feature_rows)
