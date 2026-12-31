"""Ball status, possession and ball-control features of the segments.

The possession comes from the flag of the data provider. calculate_hybrid_possession_features computes the
possession columns a second time with the hybrid possession of possession_events.py (suffix _hyb).

A slot is one player column in the tracking arrays (home slots first, then away slots); the window is start_frame
+- config.POSSESSION_WINDOW frames.
"""

import config
import numpy as np
import pandas as pd
from possession_events import possession_from_events


def _nan_stat(stat, values):
    """Applies np.nanmin or np.nanmean; returns NaN without a warning if all values are NaN."""
    return np.nan if np.isnan(values).all() else float(stat(values))


def _team_name_per_frame(possession_code):
    """Converts a floodlight Code object to an array with "Home" / "Away" per frame (None if unknown)."""
    definitions = possession_code.definitions
    return np.array(
        [None if np.isnan(code) else definitions.get(int(code)) for code in possession_code.code], dtype=object
    )


def _prepare_half(xy_objects, possession_objects, ballstatus_objects, half):
    """Per-frame arrays of one half: player-ball distances, nearest player, ball status, possession."""
    home_xy, away_xy, ball_xy = (xy_objects[half][name].xy for name in ("Home", "Away", "Ball"))

    # (n_frames, n_slots, 2)
    player_xy = np.concatenate([home_xy.reshape(len(home_xy), -1, 2), away_xy.reshape(len(away_xy), -1, 2)], axis=1)
    dist_slot_to_ball_m = np.linalg.norm(player_xy - ball_xy[:, None, :], axis=2)  # (n_frames, n_slots)

    # Nearest slot per frame; slots without data are ignored, -1 if no slot has data.
    dist_nan_as_inf = np.where(np.isnan(dist_slot_to_ball_m), np.inf, dist_slot_to_ball_m)
    nearest_slot = np.where(np.isinf(dist_nan_as_inf).all(axis=1), -1, dist_nan_as_inf.argmin(axis=1))

    return dict(
        player_x=player_xy[:, :, 0],
        ball_x=ball_xy[:, 0],
        dist_slot_to_ball_m=dist_slot_to_ball_m,
        nearest_slot=nearest_slot,
        n_home_slots=home_xy.shape[1] // 2,
        ball_status=np.asarray(ballstatus_objects[half].code),  # 1 = alive, 0 = dead
        possessing_team=_team_name_per_frame(possession_objects[half]),
    )


def calculate_possession_features(runs, pos):
    """Possession features of the segments of one match.

    Args:
        runs: Segments with the columns runId, half, team_ha, xID, start_frame, end_frame and attack_sign
            (frames are indices into the arrays of the half).
        pos: Tuple returned by floodlight's read_position_data_xml.

    Returns:
        Table with runId and the possession features.
    """
    xy_objects, possession_objects, ballstatus_objects, _, _ = pos

    half_data = {
        half: _prepare_half(xy_objects, possession_objects, ballstatus_objects, half) for half in runs["half"].unique()
    }

    feature_rows = []
    for run in runs.itertuples():
        data = half_data[run.half]
        ball_status = data["ball_status"]
        nearest_slot = data["nearest_slot"]
        possessing_team = data["possessing_team"]

        start_frame = int(run.start_frame)
        runner_slot = int(run.xID) + (0 if run.team_ha == "Home" else data["n_home_slots"])
        runner_dist_m = data["dist_slot_to_ball_m"][:, runner_slot]

        # Window clipped to the half; "before" and "after" both include the start frame.
        window_start = max(0, start_frame - config.POSSESSION_WINDOW)
        window_stop = start_frame + config.POSSESSION_WINDOW + 1  # slicing clips this at the end of the half
        window = slice(window_start, window_stop)
        before = slice(window_start, start_frame + 1)
        after = slice(start_frame, window_stop)

        run_frames = slice(start_frame, int(run.end_frame) + 1)
        team_has_ball_in_run = possessing_team[run_frames] == run.team_ha
        runner_x_rel_ball_m = run.attack_sign * (data["player_x"][run_frames, runner_slot] - data["ball_x"][run_frames])

        team_at_start = possessing_team[start_frame]
        teams_in_window = possessing_team[window]
        ball_alive_at_start = ball_status[start_frame] == 1
        runner_team_in_possession = team_at_start == run.team_ha
        runner_nearest = nearest_slot[start_frame] == runner_slot
        runner_dist_at_start_m = runner_dist_m[start_frame]

        feature_rows.append(
            dict(
                runId=run.runId,
                # ball status
                ball_alive_start=int(ball_alive_at_start),
                ball_alive_frac_win=float(np.mean(ball_status[window] == 1)),
                # possession
                possession_team_start=team_at_start,
                runner_team_in_possession_start=bool(runner_team_in_possession),
                runner_team_in_possession_win=bool(np.any(teams_in_window == run.team_ha)),
                possession_changes_in_win=len({team for team in teams_in_window if team is not None}) > 1,
                # over the whole segment
                alive_frac_run=float(np.mean(ball_status[run_frames] == 1)),
                poss_frac_run=float(np.mean(team_has_ball_in_run)),
                poss_any_run=bool(np.any(team_has_ball_in_run)),
                poss_end=bool(team_has_ball_in_run[-1]),
                ball_near_frac_run=float(np.mean(runner_dist_m[run_frames] <= config.BALL_NEAR_M)),
                # > 0 means the runner is ahead of the ball, in the attacking direction
                ball_x_rel_start_m=round(runner_x_rel_ball_m[0], 3),
                ball_x_rel_end_m=round(runner_x_rel_ball_m[-1], 3),
                # runner and ball (tracking)
                A_dist_runner_ball_start_m=round(runner_dist_at_start_m, 4),
                A_dist_runner_ball_min_win_m=round(_nan_stat(np.nanmin, runner_dist_m[window]), 4),
                A_dist_runner_ball_min_before_m=round(_nan_stat(np.nanmin, runner_dist_m[before]), 4),
                A_dist_runner_ball_min_after_m=round(_nan_stat(np.nanmin, runner_dist_m[after]), 4),
                A_dist_runner_ball_mean_win_m=round(_nan_stat(np.nanmean, runner_dist_m[window]), 4),
                A_runner_nearest_start=bool(runner_nearest),
                A_runner_nearest_frac_win=float(np.mean(nearest_slot[window] == runner_slot)),
                A_runner_carrier_start=bool(
                    ball_alive_at_start
                    and runner_team_in_possession
                    and runner_nearest
                    and runner_dist_at_start_m <= config.CARRIER_MAX_DIST_M
                ),
            )
        )

    return pd.DataFrame(feature_rows)


# Columns that depend on the possession source (possession_team_start is a team name and not a model input).
POSSESSION_COLUMNS = [
    "runner_team_in_possession_start",
    "runner_team_in_possession_win",
    "possession_changes_in_win",
    "poss_frac_run",
    "poss_any_run",
    "poss_end",
    "A_runner_carrier_start",
]
HYBRID_SUFFIX = "_hyb"


def calculate_hybrid_possession_features(runs, pos, events):
    """POSSESSION_COLUMNS computed with the hybrid possession (ball actions of the event data + ball control).

    Args:
        runs: Segments, as in calculate_possession_features.
        pos: Tuple returned by floodlight's read_position_data_xml.
        events: Event data per half and team.

    Returns:
        Table with runId and POSSESSION_COLUMNS with the suffix HYBRID_SUFFIX.
    """
    xy, dfl_possession, ballstatus, teamsheets, pitch = pos
    hybrid, _ = possession_from_events(
        xy, ballstatus, teamsheets, events, dfl_possession, use_events=True, use_control=True
    )
    features = calculate_possession_features(runs, (xy, hybrid, ballstatus, teamsheets, pitch))
    return features[["runId"] + POSSESSION_COLUMNS].rename(columns={c: c + HYBRID_SUFFIX for c in POSSESSION_COLUMNS})
