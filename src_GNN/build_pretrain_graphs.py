"""Unlabelled graph windows from all seven matches, for the self-supervised pretraining (pretrain.py).

Same format as build_graphs.py (one window per sample, nodes in the same order), but the windows are sampled from
the raw tracking data instead of the segments, so matches without features or labels (J03WOY, J03WPY, J03WR9) and
the second half of J03WQQ can be used too. No labels are read. pretrain.py leaves out J03WOY.

WINDOWS_PER_HALF windows per half, each with a random start frame with the ball in play, a random outfield player on
the pitch as runner, and a length drawn from the durations of the candidate segments. RUN_LIKE_SHARE of them must
reach running pace (14 km/h) inside the window; the rest are unrestricted. attack_sign per team and half comes
from the mean x of the goalkeeper and is checked against the feature table where it exists.

Usage (environment ``discretization``):
    python build_pretrain_graphs.py

Output: <config.GNN_DIR>/pretrain_<match>.npz (is_gt = -1)
"""

import os

import build_graphs as bg
import numpy as np
import pandas as pd

# The windows have no labels, so all matchings share one copy.
bg.OUTPUT_DIR = bg.config.GNN_DIR

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
WINDOWS_PER_HALF = 10_000
RUN_LIKE_SHARE = 0.5
RUN_PACE_MPS = bg.config.SPEED_THRESHOLDS["jogging"] / 3.6
SEED = 0


def attack_signs(xy, teamsheets, half):
    """+1 if the team attacks towards +x in this half (its goalkeeper stands at negative x)."""
    signs = {}
    for team in ("Home", "Away"):
        keepers = sorted(bg.goalkeeper_columns(teamsheets[team]))
        x = xy[half][team].x[:, keepers]
        signs[team] = 1 if np.nanmean(x) < 0 else -1
    return signs


def runner_peak_speed(sx, sy, column, start, end):
    """Peak speed (m/s) in the window, from the filtered positions sx, sy."""
    px, py = sx[start : end + 1, column], sy[start : end + 1, column]
    speed = np.hypot(np.diff(px), np.diff(py)) * bg.FRAMERATE
    return np.nanmax(speed) if np.isfinite(speed).any() else 0.0


def sample_windows(match_id, xy, xy_smooth, ballstatus, teamsheets, durations, rng):
    """Random windows of one match, in the segment format of build_graphs.build_match."""
    rows = []
    for half in xy:
        alive = np.asarray(ballstatus[half].code) == 1
        n_frames = len(alive)
        starts = np.where(alive)[0]
        starts = starts[(starts >= bg.PRE_RUN_FRAMES) & (starts < n_frames - bg.FRAMERATE)]
        signs = attack_signs(xy, teamsheets, half)
        keepers = {team: bg.goalkeeper_columns(teamsheets[team]) for team in ("Home", "Away")}
        n_run_like = int(RUN_LIKE_SHARE * WINDOWS_PER_HALF)
        done = 0
        while done < WINDOWS_PER_HALF:
            start = int(rng.choice(starts))
            team = rng.choice(["Home", "Away"])
            x = xy[half][team].x
            players = [c for c in bg.on_pitch_columns(x, start, limit=99) if c not in keepers[team]]
            if not players:
                continue
            column = int(rng.choice(players))
            end = min(start + int(rng.choice(durations) * bg.FRAMERATE), n_frames - 1)
            sx, sy = xy_smooth[half][team].x, xy_smooth[half][team].y
            if done < n_run_like and runner_peak_speed(sx, sy, column, start, end) < RUN_PACE_MPS:
                continue
            rows.append(
                dict(
                    runId=f"pre_{match_id}_{half}_{team}_{column}_{start}",
                    half=half,
                    team_ha=team,
                    xID=column,
                    start_frame=start,
                    end_frame=end,
                    attack_sign=signs[team],
                    is_gt=-1,
                )
            )
            done += 1
    return pd.DataFrame(rows)


def check_attack_signs(match_id, windows):
    """Compares attack_sign with the feature table where the match has one; returns the number of checks."""
    table = pd.read_csv(bg.config.ALL_FEATURES_EVAL_FILE, usecols=["match_id", "half", "team_ha", "attack_sign"])
    known = table[table.match_id == match_id].drop_duplicates(["half", "team_ha"])
    mine = windows.drop_duplicates(["half", "team_ha"])[["half", "team_ha", "attack_sign"]]
    both = known.merge(mine, on=["half", "team_ha"], suffixes=("_table", "_gk"))
    if (both.attack_sign_table != both.attack_sign_gk).any():
        raise ValueError(f"{match_id}: goalkeeper-based attack_sign disagrees with the feature table\n{both}")
    return len(both)


def main():
    """Samples and saves the windows of every match that has no file yet."""
    os.makedirs(bg.OUTPUT_DIR, exist_ok=True)
    runs = bg.candidate_runs()
    durations = ((runs.end_frame - runs.start_frame) / bg.FRAMERATE).to_numpy()
    rng = np.random.default_rng(SEED)
    for match_id in MATCHES:
        if os.path.exists(os.path.join(bg.OUTPUT_DIR, f"pretrain_{match_id}.npz")):
            print(f"{match_id}: exists, skipped", flush=True)
            continue
        tracking = bg.load_tracking(match_id)
        xy, _, ballstatus, teamsheets, _ = tracking
        xy_smooth = bg.smooth_positions(xy)
        windows = sample_windows(match_id, xy, xy_smooth, ballstatus, teamsheets, durations, rng)
        checked = check_attack_signs(match_id, windows)
        print(f"{match_id}: attack_sign checked for {checked} team-halves", flush=True)
        bg.build_match(match_id, windows, tracking=tracking, prefix="pretrain", xy_smooth=xy_smooth)


if __name__ == "__main__":
    main()
