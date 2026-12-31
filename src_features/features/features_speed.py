"""Speed, acceleration and metabolic power features of the segments.

All quantities come from the Butterworth-filtered positions. Velocities are in km/h, accelerations in m/s^2,
metabolic power in W/kg and energy in J/kg.
"""

import config
import numpy as np
import pandas as pd

FRAMERATE = config.FRAMERATE
PRE_RUN_WINDOW = config.PRE_RUN_WINDOW
PRE_RUN_WINDOW_1S = config.PRE_RUN_WINDOW_1S
PRE_RUN_WINDOW_05S = config.PRE_RUN_WINDOW_05S
EARLY_RUN_WINDOW = config.EARLY_RUN_WINDOW

MIN_START_VELOCITY = config.MIN_START_VELOCITY

SPEED_THRESHOLDS = config.SPEED_THRESHOLDS

PRE_RUN_VELOCITY_COLUMNS = [
    "pre_run_start_vel",
    "pre_run_start_vel_1s",
    "pre_run_start_vel_05s",
    "post_run_start_vel",
    "pre_run_mean_vel",
    "avg_post_start_vel",
    "pre_post_run_mean_vel_change",
    "post_run_start_vel_change",
    "pre_run_vel_change",
]


def calculate_velocity_features(runs, team_positions, velocity_model):
    """Velocity features of every segment: start, end, mean and peak speed, speed category, speed changes.

    Pre-run features use the PRE_RUN_WINDOW frames before the start frame and are NaN if the segment starts
    earlier in the half than that.

    Args:
        runs: Segment table.
        team_positions: Filtered floodlight XY object per (half, team).
        velocity_model: floodlight VelocityModel.

    Returns:
        Table with runId and the velocity features.
    """
    velocity_cache = {}
    for half, team in runs[["half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None):
        velocity_model.fit(team_positions[(half, team)])
        velocity_cache[(half, team)] = velocity_model.velocity().property.copy()

    rows = []
    for _, row in runs.iterrows():
        start_frame = row["start_frame"]
        end_frame = row["end_frame"]
        player = row["xID"]
        half = row["half"]
        team = row["team_ha"]

        vel = velocity_cache[(half, team)]
        if start_frame < 0 or end_frame < start_frame or end_frame >= len(vel):
            raise ValueError(f"Invalid run boundaries: {start_frame}-{end_frame}")
        if not (0 <= player < vel.shape[1]):
            raise IndexError(f"Player index {player} is outside the available columns.")

        # m/s -> km/h
        run_vel = vel[start_frame : end_frame + 1, player] * 3.6
        start_v = vel[start_frame, player] * 3.6
        end_v = vel[end_frame, player] * 3.6

        pre_start = start_frame - PRE_RUN_WINDOW
        pre_start_1s = start_frame - PRE_RUN_WINDOW_1S
        pre_start_05s = start_frame - PRE_RUN_WINDOW_05S
        post_start = start_frame + PRE_RUN_WINDOW

        v_start = round((start_v), 3)
        v_end = round((end_v), 3)

        avg_velocity = round(np.nanmean(run_vel), 3)
        peak_velocity_kmh = round(np.nanmax(run_vel), 3)

        if pre_start >= 0:
            # The pre-run windows end before the start frame; the post-start window includes its last frame.
            pre_vel = vel[pre_start:start_frame, player] * 3.6
            pre_vel_1s = vel[pre_start_1s:start_frame, player] * 3.6
            pre_vel_05s = vel[pre_start_05s:start_frame, player] * 3.6
            post_vel = vel[start_frame : post_start + 1, player] * 3.6

            pre_mean_vel = round(np.nanmean(pre_vel), 3)
            post_mean_vel = round(np.nanmean(post_vel), 3)
            pre_run = {
                "pre_run_start_vel": round(pre_vel[0], 3),
                "pre_run_start_vel_1s": round(pre_vel_1s[0], 3),
                "pre_run_start_vel_05s": round(pre_vel_05s[0], 3),
                "post_run_start_vel": round(post_vel[-1], 3),
                "pre_run_mean_vel": pre_mean_vel,
                "avg_post_start_vel": post_mean_vel,
                "pre_post_run_mean_vel_change": round(post_mean_vel - pre_mean_vel, 3),
                "post_run_start_vel_change": round(post_vel[-1] - post_vel[0], 3),
                "pre_run_vel_change": round(pre_vel[-1] - pre_vel[0], 3),
            }
        else:
            pre_run = dict.fromkeys(PRE_RUN_VELOCITY_COLUMNS, np.nan)

        # Speed change over the first EARLY_RUN_WINDOW frames; NaN if the segment is shorter.
        early_end = min(
            start_frame + EARLY_RUN_WINDOW - 1,
            end_frame,
        )
        early_vel = vel[start_frame : early_end + 1, player] * 3.6
        early_change = round(early_vel[-1] - early_vel[0], 3) if len(early_vel) == EARLY_RUN_WINDOW else np.nan

        # Increase from the start speed to the peak speed, relative (%) and absolute.
        rel_velo_increase_value = (
            round((((peak_velocity_kmh - v_start) / v_start) * 100), 3) if v_start >= MIN_START_VELOCITY else np.nan
        )
        abs_increase_value = round((peak_velocity_kmh - v_start), 3)

        # Relative increase to the peak speed within the first 0.5 s and 1 s; NaN if the segment is shorter.
        frame_05s = start_frame + round(0.5 * FRAMERATE)
        frame_10s = start_frame + round(1.0 * FRAMERATE)

        if end_frame >= frame_05s and v_start >= MIN_START_VELOCITY:
            v_05s = np.nanmax(vel[start_frame : frame_05s + 1, player]) * 3.6
            increase_05s = ((v_05s - v_start) / v_start) * 100
        else:
            increase_05s = np.nan

        if end_frame >= frame_10s and v_start >= MIN_START_VELOCITY:
            v_10s = np.nanmax(vel[start_frame : frame_10s + 1, player]) * 3.6
            increase_10s = ((v_10s - v_start) / v_start) * 100
        else:
            increase_10s = np.nan

        duration = (end_frame - start_frame) / FRAMERATE

        thresholds = SPEED_THRESHOLDS
        if peak_velocity_kmh < thresholds["walking"]:
            speed_cat = "walking"
        elif peak_velocity_kmh < thresholds["jogging"]:
            speed_cat = "jogging"
        elif peak_velocity_kmh < thresholds["running"]:
            speed_cat = "running"
        else:
            speed_cat = "sprinting"

        rows.append(
            {
                "duration_s": duration,
                "start_velocity": v_start,
                "end_velocity": v_end,
                "avg_velocity": avg_velocity,
                "peak_velocity": peak_velocity_kmh,
                "speed_category": speed_cat,
                "rel_vel_increase": rel_velo_increase_value,
                "abs_vel_increase": abs_increase_value,
                "rel_vel_increase_05s": round(increase_05s, 2) if not np.isnan(increase_05s) else np.nan,
                "rel_vel_increase_1s": round(increase_10s, 2) if not np.isnan(increase_10s) else np.nan,
                **pre_run,
                "early_vel_change": early_change,
                "vel_change": round(run_vel[-1] - run_vel[0], 3),
                "vel_range": round(np.nanmax(run_vel) - np.nanmin(run_vel), 3),
            }
        )

    table = pd.DataFrame(rows, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def calculate_acceleration_features(runs, team_positions, acceleration_model):
    """Acceleration features of every segment: start, end, mean and peak, pre-run and early-run acceleration.

    Args:
        runs: Segment table.
        team_positions: Filtered floodlight XY object per (half, team).
        acceleration_model: floodlight AccelerationModel.

    Returns:
        Table with runId and the acceleration features.
    """
    accel_cache = {}
    for half, team in runs[["half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None):
        acceleration_model.fit(team_positions[(half, team)])
        accel_cache[(half, team)] = acceleration_model.acceleration().property.copy()

    rows = []
    for _, row in runs.iterrows():
        start_frame = row["start_frame"]
        end_frame = row["end_frame"]
        player = row["xID"]
        half = row["half"]
        team = row["team_ha"]

        accel = accel_cache[(half, team)]

        pre_start = start_frame - PRE_RUN_WINDOW
        pre_start_1s = start_frame - PRE_RUN_WINDOW_1S
        pre_start_05s = start_frame - PRE_RUN_WINDOW_05S

        a_start = round((accel[start_frame, player]), 3)
        a_end = round((accel[end_frame, player]), 3)
        run_accel = accel[start_frame : end_frame + 1, player]
        avg_acceleration = round(np.nanmean(run_accel), 3)
        peak_acceleration = round(np.nanmax(run_accel), 3)

        if pre_start >= 0:
            # The pre-run windows end before the start frame.
            pre_accel = accel[pre_start:start_frame, player]
            pre_accel_1s = accel[pre_start_1s:start_frame, player]
            pre_accel_05s = accel[pre_start_05s:start_frame, player]

            pre_run = [
                round(pre_accel[0], 3),
                round(np.nanmean(pre_accel), 3),
                round(pre_accel_1s[0], 3),
                round(pre_accel_05s[0], 3),
            ]
        else:
            pre_run = [np.nan] * 4

        # Mean acceleration over the first EARLY_RUN_WINDOW frames (the initial acceleration phase); NaN if the
        # segment is shorter.
        early_end = min(
            start_frame + EARLY_RUN_WINDOW - 1,
            end_frame,
        )
        early_acc = accel[start_frame : early_end + 1, player]
        early_mean = round(np.nanmean(early_acc), 3) if len(early_acc) == EARLY_RUN_WINDOW else np.nan

        rows.append([a_start, a_end, avg_acceleration, peak_acceleration, *pre_run, early_mean])

    columns = [
        "start_accel",
        "end_accel",
        "avg_accel",
        "peak_accel",
        "pre_start_accel",
        "pre_start_mean_accel",
        "pre_start_1s_accel",
        "pre_start_05s_accel",
        "early_mean_accel",
    ]
    table = pd.DataFrame(rows, columns=columns, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def calculate_metabolic_power_features(runs, xy, team_positions, metabolic_power_model):
    """Metabolic power features of every segment: start, mean and peak power, total energy.

    Args:
        runs: Segment table.
        xy: Raw floodlight XY objects per half and team (for the framerate).
        team_positions: Filtered floodlight XY object per (half, team).
        metabolic_power_model: floodlight MetabolicPowerModel.

    Returns:
        Table with runId and the metabolic power features (NaN if the segment has no valid value).
    """
    power_cache = {}
    dt_cache = {}
    for half, team in runs[["half", "team_ha"]].drop_duplicates().itertuples(index=False, name=None):
        metabolic_power_model.fit(team_positions[(half, team)])
        power_cache[(half, team)] = metabolic_power_model.metabolic_power().property.copy()
        dt_cache[(half, team)] = 1.0 / xy[half][team].framerate

    rows = []
    for _, row in runs.iterrows():
        start_frame = row["start_frame"]
        end_frame = row["end_frame"]
        player = row["xID"]
        half = row["half"]
        team = row["team_ha"]

        metab_power = power_cache[(half, team)]
        dt = dt_cache[(half, team)]

        run_power = metab_power[start_frame : end_frame + 1, player]
        valid_power = run_power[~np.isnan(run_power)]
        if len(valid_power) == 0:
            rows.append([np.nan] * 4)
        else:
            rows.append(
                [
                    round(metab_power[start_frame, player], 3),
                    round(np.nansum(run_power) * dt, 3),
                    round(np.nanmean(run_power), 3),
                    round(np.nanmax(run_power), 3),
                ]
            )

    columns = ["start_metaPowerWkg", "total_metaPowerJkg", "avg_metaPowerWkg", "peak_metaPowerWkg"]
    table = pd.DataFrame(rows, columns=columns, index=runs.index)
    table.insert(0, "runId", runs["runId"])
    return table


def speed_features(runs, xy, team_positions, velocity_model, acceleration_model, metabolic_power_model):
    """Computes all speed, acceleration and metabolic power features.

    Returns:
        Table with runId and all features of this module.
    """
    df_velocity_features = calculate_velocity_features(runs, team_positions, velocity_model)
    df_acceleration_features = calculate_acceleration_features(runs, team_positions, acceleration_model)
    df_metabolic_power_features = calculate_metabolic_power_features(runs, xy, team_positions, metabolic_power_model)

    df_speed_features = df_velocity_features.merge(df_acceleration_features, on="runId").merge(
        df_metabolic_power_features, on="runId"
    )
    return df_speed_features
