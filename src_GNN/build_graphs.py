"""Turns segments into sequences of player graphs for the GNN.

One sample per segment: a 5 Hz sequence from 1 s before the segment to 0.5 s after it, each step a graph of 23
nodes in a fixed order: runner (0), teammates (1-10), opponents (11-21), ball (22). Coordinates are in the
attacking direction of the runner (x and y multiplied by attack_sign); the pitch is rotated, not mirrored.

Stored per match in OUTPUT_DIR/graphs_<match>.npz: nodes (runs, T, 23, NODE_FEATURES), steps (runs, T,
STEP_FEATURES), node_mask (runs, T, 23; node has tracking data), step_mask (runs, T; step exists), runId, is_gt.

Usage (environment ``discretization``):
    RIB_GT_MATCHING=coverIoU python build_graphs.py
"""

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{PROJECT_ROOT}/src_features/features")
import config
from features_all import find_match_file, read_position_data_xml, smooth_positions

OUTPUT_DIR = config.GNN_GRAPH_DIR

FRAMERATE = config.FRAMERATE
STEP_FRAMES = 5  # 25 fps -> 5 Hz
PRE_RUN_FRAMES = FRAMERATE  # 1 s of context before the segment
POST_RUN_FRAMES = FRAMERATE // 2  # 0.5 s after it
MAX_STEPS = 64  # 12.8 s; longer segments are cut at the end
VELOCITY_HALF_WINDOW = 1  # central difference on the filtered positions, as floodlight's VelocityModel

N_TEAMMATES = 10
N_OPPONENTS = 11
N_NODES = 1 + N_TEAMMATES + N_OPPONENTS + 1
BALL_NODE = N_NODES - 1

NODE_FEATURES = ["x", "y", "vx", "vy", "is_runner", "is_teammate", "is_opponent", "is_ball", "is_goalkeeper"]
STEP_FEATURES = ["runner_team_has_ball", "opponent_has_ball", "ball_alive", "in_run", "time_since_start"]

HALF_LENGTH_M = 52.5
HALF_WIDTH_M = 34.0
VELOCITY_SCALE_MPS = 10.0
TIME_SCALE_S = 10.0


def candidate_runs():
    """Superset of the candidates of the rules: ball alive at the start, running pace or faster, no goalkeepers."""
    runs = pd.read_csv(
        config.ALL_FEATURES_EVAL_FILE,
        low_memory=False,
        usecols=[
            "runId",
            "match_id",
            "half",
            "team_ha",
            "xID",
            "start_frame",
            "end_frame",
            "attack_sign",
            "is_gt",
            "peak_velocity",
            "ball_alive_start",
            "position",
        ],
    )
    keep = (
        (runs["peak_velocity"] >= config.SPEED_THRESHOLDS["jogging"])
        & (runs["ball_alive_start"] == 1)
        & (runs["position"] != "TW")
    )
    return runs[keep].reset_index(drop=True)


def goalkeeper_columns(teamsheet):
    return set(teamsheet.teamsheet.loc[teamsheet.teamsheet["position"] == "TW", "xID"].astype(int))


def on_pitch_columns(x_positions, frame, exclude=None, limit=11):
    """Player columns with data at ``frame``, at most ``limit``."""
    columns = [c for c in np.where(np.isfinite(x_positions[frame]))[0] if c != exclude]
    return columns[:limit]


def window_frames(start, end, n_frames):
    """Frames of the 5 Hz steps of one segment, inside the half."""
    frames = np.arange(start - PRE_RUN_FRAMES, end + POST_RUN_FRAMES + 1, STEP_FRAMES)[:MAX_STEPS]
    return frames[(frames >= 0) & (frames < n_frames)]


def positions_and_velocity(x, y, sx, sy, frames, columns, attack_sign):
    """Normalised positions (raw x, y) and velocities (filtered sx, sy) in the attacking direction.

    Returns:
        Array (frames, columns, 4): x, y, vx, vy.
    """
    n = len(x)
    before = np.clip(frames - VELOCITY_HALF_WINDOW, 0, n - 1)
    after = np.clip(frames + VELOCITY_HALF_WINDOW, 0, n - 1)
    dt = np.maximum(after - before, 1)[:, None] / FRAMERATE
    px, py = attack_sign * x[np.ix_(frames, columns)], attack_sign * y[np.ix_(frames, columns)]
    vx = attack_sign * (sx[np.ix_(after, columns)] - sx[np.ix_(before, columns)]) / dt
    vy = attack_sign * (sy[np.ix_(after, columns)] - sy[np.ix_(before, columns)]) / dt
    return np.stack([px / HALF_LENGTH_M, py / HALF_WIDTH_M, vx / VELOCITY_SCALE_MPS, vy / VELOCITY_SCALE_MPS], axis=-1)


def load_tracking(match_id):
    position_file = find_match_file("DFL_04_03_positions_raw_observed", match_id)
    info_file = find_match_file("DFL_02_01_matchinformation", match_id)
    return read_position_data_xml(position_file, info_file)


def build_match(match_id, runs, tracking=None, prefix="graphs", xy_smooth=None):
    """Builds and saves the graphs of the segments of one match.

    Args:
        match_id: Match id.
        runs: Segments (runId, half, team_ha, xID, start_frame, end_frame, attack_sign, is_gt).
        tracking: Position data from load_tracking, if already loaded.
        prefix: Prefix of the output file.
        xy_smooth: smooth_positions(xy), if already computed; the velocities come from the filtered positions.
    """
    xy, possession, ballstatus, teamsheets, _ = tracking or load_tracking(match_id)
    xy_smooth = xy_smooth or smooth_positions(xy)
    goalkeepers = {team: goalkeeper_columns(teamsheets[team]) for team in ("Home", "Away")}

    n_runs = len(runs)
    nodes = np.zeros((n_runs, MAX_STEPS, N_NODES, len(NODE_FEATURES)), dtype=np.float16)
    steps = np.zeros((n_runs, MAX_STEPS, len(STEP_FEATURES)), dtype=np.float16)
    node_mask = np.zeros((n_runs, MAX_STEPS, N_NODES), dtype=bool)
    step_mask = np.zeros((n_runs, MAX_STEPS), dtype=bool)

    for half, half_runs in runs.groupby("half"):
        ball_x, ball_y = xy[half]["Ball"].x[:, 0], xy[half]["Ball"].y[:, 0]
        ball_sx, ball_sy = xy_smooth[half]["Ball"].x[:, [0]], xy_smooth[half]["Ball"].y[:, [0]]
        code = np.asarray(possession[half].code, dtype=float)
        team_code = {name: code_value for code_value, name in possession[half].definitions.items()}
        alive = np.asarray(ballstatus[half].code) == 1

        for i, run in zip(half_runs.index, half_runs.itertuples()):
            team, opponent = run.team_ha, ("Away" if run.team_ha == "Home" else "Home")
            team_x, team_y = xy[half][team].x, xy[half][team].y
            opp_x, opp_y = xy[half][opponent].x, xy[half][opponent].y
            smooth = {
                team: (xy_smooth[half][team].x, xy_smooth[half][team].y),
                opponent: (xy_smooth[half][opponent].x, xy_smooth[half][opponent].y),
            }
            frames = window_frames(run.start_frame, run.end_frame, len(team_x))
            sign = run.attack_sign
            t = len(frames)

            teammates = on_pitch_columns(team_x, run.start_frame, exclude=run.xID, limit=N_TEAMMATES)
            opponents = on_pitch_columns(opp_x, run.start_frame, limit=N_OPPONENTS)
            groups = [
                (slice(0, 1), team_x, team_y, *smooth[team], [run.xID], 0, goalkeepers[team]),
                (slice(1, 1 + len(teammates)), team_x, team_y, *smooth[team], teammates, 1, goalkeepers[team]),
                (
                    slice(1 + N_TEAMMATES, 1 + N_TEAMMATES + len(opponents)),
                    opp_x,
                    opp_y,
                    *smooth[opponent],
                    opponents,
                    2,
                    goalkeepers[opponent],
                ),
            ]
            for node_slice, x, y, sx, sy, columns, role, keepers in groups:
                if not columns:
                    continue
                values = positions_and_velocity(x, y, sx, sy, frames, columns, sign)
                nodes[i, :t, node_slice, :4] = np.nan_to_num(values)
                nodes[i, :t, node_slice, 4 + role] = 1
                nodes[i, :t, node_slice, 8] = [c in keepers for c in columns]
                node_mask[i, :t, node_slice] = np.isfinite(values).all(axis=-1)

            ball = positions_and_velocity(ball_x[:, None], ball_y[:, None], ball_sx, ball_sy, frames, [0], sign)[:, 0]
            nodes[i, :t, BALL_NODE, :4] = np.nan_to_num(ball)
            nodes[i, :t, BALL_NODE, 7] = 1
            node_mask[i, :t, BALL_NODE] = np.isfinite(ball).all(axis=-1)

            steps[i, :t, 0] = code[frames] == team_code[team]
            steps[i, :t, 1] = code[frames] == team_code[opponent]
            steps[i, :t, 2] = alive[frames]
            steps[i, :t, 3] = (frames >= run.start_frame) & (frames <= run.end_frame)
            steps[i, :t, 4] = (frames - run.start_frame) / FRAMERATE / TIME_SCALE_S
            step_mask[i, :t] = True

    np.savez_compressed(
        os.path.join(OUTPUT_DIR, f"{prefix}_{match_id}.npz"),
        nodes=nodes,
        steps=steps,
        node_mask=node_mask,
        step_mask=step_mask,
        runId=runs["runId"].to_numpy(dtype=str),
        is_gt=runs["is_gt"].to_numpy(dtype=np.int8),
        node_features=np.array(NODE_FEATURES),
        step_features=np.array(STEP_FEATURES),
    )
    print(
        f"{match_id}: {n_runs} runs, {int(runs.is_gt.sum())} GT, "
        f"runner missing in {int((~node_mask[:, :, 0] & step_mask).sum())} of {int(step_mask.sum())} steps",
        flush=True,
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    runs = candidate_runs()
    print(f"{len(runs)} candidate runs, {int(runs.is_gt.sum())} GT", flush=True)
    for match_id, match_runs in runs.groupby("match_id"):
        build_match(match_id, match_runs.reset_index(drop=True))


if __name__ == "__main__":
    main()
