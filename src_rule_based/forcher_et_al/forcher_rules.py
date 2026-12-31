"""Baseline: the deep-run rules of Forcher et al., implemented on the raw tracking data (frame level, 25 Hz).

The criteria of the paper, for every outfield player of the team in possession:
    (i) a speed of at least 21 km/h (high-intensity run)
    (ii) "a minimum of 15 m vertical distance to the last defender", which the runner "decrease[s] to a minimum of
        4 m at least once during the run"
    (iii) a direction of at most 45 degrees to the attacking direction
    (iv) at least 1 s in which (i) to (iii) hold
    (v) ball possession of the own team

The implementation does not use the discretization of this repository:
    - speed and direction from the player's positions (central difference over +-2 frames, moving average over
      5 frames)
    - vertical distance = x of the last defender minus x of the runner in the attacking direction (last defender =
      deepest outfield player of the opponent); > 0 in front of the line, <= 0 beyond it
    - possession = possession flag of the runner's team and ball alive (tracking data)
    - goalkeepers are never runners

Two points of the paper can be read in two ways, which gives four variants. Extent: "strict" takes a maximal
interval in which (i), (iii) and (v) hold and that lasts at least 1 s; "lenient" takes a maximal interval at running
pace (>= 14 km/h) with (iii) and (v) that contains at least 1 s at >= 21 km/h. Start: "ge15" requires a distance of
at least 15 m before it reaches 4 m; "le15" a distance of at most 15 m at the start, then at most 4 m.

Usage (environment ``discretization``):
    python forcher_rules.py [match ...]   (default: the four annotated matches)

Output: data/results/rules/forcher/deep_runs_<variant>.csv (match_id, half, team_ha, jID, start_frame, end_frame,
duration_s, peak_kmh, gap_start_m, gap_min_m); forcher_eval.py evaluates them.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_features/features")
import config
from features_all import find_match_file, read_position_data_xml

FPS = 25
SPEED_HIGH_KMH = 21.0
SPEED_RUN_KMH = 14.0  # running pace, lower bound of the speed category "running"
MAX_ANGLE_DEG = 45.0
MIN_DURATION_S = 1.0
GAP_FAR_M, GAP_NEAR_M = 15.0, 4.0
HALF_WINDOW = 2  # central difference over +-2 frames
SMOOTH = 5  # moving average of the velocity
OUT_DIR = f"{REPO_ROOT}/data/results/rules/forcher"


def smooth(a, n=SMOOTH):
    kernel = np.ones(n) / n
    return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="same"), 0, a)


def velocity(x, y):
    """Velocity (m/s) per frame and player; NaN where the player has no data."""
    vx, vy = np.full_like(x, np.nan), np.full_like(y, np.nan)
    h = HALF_WINDOW
    vx[h:-h] = (x[2 * h :] - x[: -2 * h]) / (2 * h / FPS)
    vy[h:-h] = (y[2 * h :] - y[: -2 * h]) / (2 * h / FPS)
    return smooth(vx), smooth(vy)


def intervals(mask):
    """(start, end) inclusive of every maximal True stretch."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    change = np.diff(padded)
    return list(zip(np.where(change == 1)[0], np.where(change == -1)[0] - 1))


def longest_true(mask):
    return max((e - s + 1 for s, e in intervals(mask)), default=0)


def proximity_ok(gap, start_reading):
    """Criterion (ii) for the distance to the last defender over one run.

    Args:
        gap: Distance to the last defender per frame of the run.
        start_reading: "ge15" or "le15", see the module docstring.

    Returns:
        True if the run meets the criterion.
    """
    near = np.where(gap <= GAP_NEAR_M)[0]
    if len(near) == 0:
        return False
    if start_reading == "le15":
        return bool(gap[0] <= GAP_FAR_M)
    far_before = np.fmax.accumulate(np.nan_to_num(gap, nan=-np.inf))  # largest distance up to each frame
    return bool((far_before[near] >= GAP_FAR_M).any())


def detect(match_id, directions):
    """All deep runs of one match in every variant.

    Args:
        match_id: Match id, e.g. "J03WMX".
        directions: Playing directions per match, team and half.

    Returns:
        One row per run and variant (column ``variant``).
    """
    xy, possession, ballstatus, teamsheets, _ = read_position_data_xml(
        find_match_file("DFL_04_03_positions_raw_observed", match_id),
        find_match_file("DFL_02_01_matchinformation", match_id),
    )
    rows = []
    for half in ("firstHalf", "secondHalf"):
        code = np.asarray(possession[half].code, dtype=float)
        team_code = {name: c for c, name in possession[half].definitions.items()}
        alive = np.asarray(ballstatus[half].code) == 1
        for team in ("Home", "Away"):
            opponent = "Away" if team == "Home" else "Home"
            home_sign = 1 if directions[match_id]["Home"][half] == "left_to_right" else -1  # only Home is stored
            sign = home_sign if team == "Home" else -home_sign
            sheet, opp_sheet = teamsheets[team].teamsheet, teamsheets[opponent].teamsheet
            x, y = sign * xy[half][team].x, sign * xy[half][team].y
            opp_x = sign * xy[half][opponent].x
            opp_gk = opp_sheet.loc[opp_sheet.position == "TW", "xID"].astype(int).tolist()
            opp_field = [c for c in range(opp_x.shape[1]) if c not in opp_gk]
            with np.errstate(all="ignore"):
                last_defender = np.nanmax(opp_x[:, opp_field], axis=1)
            own_ball = (code == team_code[team]) & alive
            vx, vy = velocity(x, y)
            speed_kmh = np.hypot(vx, vy) * 3.6
            with np.errstate(invalid="ignore"):
                angle_ok = (vx > 0) & (np.abs(vy) <= np.tan(np.radians(MAX_ANGLE_DEG)) * vx)
            for player in sheet[sheet.position != "TW"].itertuples():
                column = int(player.xID)
                if column >= x.shape[1]:
                    continue
                gap = last_defender - x[:, column]
                with np.errstate(invalid="ignore"):
                    high = (speed_kmh[:, column] >= SPEED_HIGH_KMH) & angle_ok[:, column] & own_ball
                    running = (speed_kmh[:, column] >= SPEED_RUN_KMH) & angle_ok[:, column] & own_ball
                for extent, base in (("strict", high), ("lenient", running)):
                    for s, e in intervals(base):
                        if longest_true(high[s : e + 1]) < MIN_DURATION_S * FPS:
                            continue
                        for start_reading in ("ge15", "le15"):
                            if proximity_ok(gap[s : e + 1], start_reading):
                                rows.append(
                                    dict(
                                        variant=f"{extent}_{start_reading}",
                                        match_id=match_id,
                                        half=half,
                                        team_ha=team,
                                        jID=int(player.jID),
                                        player=player.player,
                                        start_frame=int(s),
                                        end_frame=int(e),
                                        duration_s=(e - s + 1) / FPS,
                                        peak_kmh=float(np.nanmax(speed_kmh[s : e + 1, column])),
                                        gap_start_m=float(gap[s]),
                                        gap_min_m=float(np.nanmin(gap[s : e + 1])),
                                    )
                                )
    return pd.DataFrame(rows)


def main(matches):
    with open(config.DIRECTIONS_FILE) as file:
        directions = json.load(file)
    os.makedirs(OUT_DIR, exist_ok=True)
    found = pd.concat([detect(m, directions) for m in matches])
    suffix = "" if set(matches) == set(config.DEFAULT_MATCH_IDS) else "_" + "_".join(matches)
    for variant, runs in found.groupby("variant"):
        path = os.path.join(OUT_DIR, f"deep_runs_{variant}{suffix}.csv")
        runs.drop(columns="variant").to_csv(path, index=False)
        print(f"{variant}: {len(runs)} deep runs {runs.groupby('match_id').size().to_dict()} -> {path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(config.DEFAULT_MATCH_IDS))
