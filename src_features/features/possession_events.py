"""Hybrid ball possession from the event data and the tracking data.

The possession flag of the data provider lags behind changes of possession. The event data names the player of
every ball action, but its timestamps are about 1 s late and spread over several seconds. Every ball action is
therefore moved to the frame at which its player is closest to the ball near the event time. Possession at a frame
is the team of the last such ball action or of the last start of clear ball control in the tracking; nobody owns the
ball while it is dead. A duel counts for its winner only if the winner gets the ball.

possession_from_events returns a floodlight Code per half with the same definitions as the provider flag, so
features_possession.calculate_possession_features can use it in place of the flag.
"""

import numpy as np
from floodlight import Code

FRAMERATE = 25
BALL_ACTIONS = (
    "Play_",
    "ShotAtGoal",
    "OtherBallAction",
    "BallClaiming",
    "KickOff",
    "ThrowIn",
    "FreeKick",
    "GoalKick",
    "CornerKick",
    "Penalty",
)
CONTROL_DIST_M = 1.0  # clear control in the tracking: a player this close to the ball,
CONTROL_FREE_M = 2.5  # no opponent this close,
CONTROL_MAX_SPEED = 6.0  # the ball slower than this (m/s),
CONTROL_MIN_FRAMES = 3  # for at least this many frames
SEARCH_S = 3.0  # search window (s) around the event time, after correcting the median delay
MAX_SNAP_DIST_M = 1.5  # actions whose player never comes this close to the ball are dropped


def _player_columns(teamsheets):
    """Maps the player id (pID) to (team, column in the tracking arrays)."""
    return {
        row.pID: (team, int(row.xID)) for team in ("Home", "Away") for row in teamsheets[team].teamsheet.itertuples()
    }


def _ball_actions(events_half, players):
    """Returns (event frame, team, player column) for every ball action of a player, in time order."""
    actions = []
    for team in ("Home", "Away"):
        for event in events_half[team].events.itertuples():
            if event.eID.startswith(BALL_ACTIONS) and event.pID in players:
                actions.append((event.gameclock, *players[event.pID]))
            elif event.eID == "TacklingGame" and isinstance(event.qualifier, dict):
                qualifier = event.qualifier
                won_ball = (
                    qualifier.get("WinnerRole") == "withBallControl" or qualifier.get("PossessionChange") == "true"
                )
                if qualifier.get("Winner") in players and won_ball:
                    actions.append((event.gameclock, *players[qualifier["Winner"]]))
    actions.sort(key=lambda a: a[0])
    return [(int(round(clock * FRAMERATE)), team, column) for clock, team, column in actions]


def _distance_to_ball(xy_half, team, column, lo, hi):
    player = xy_half[team].xy[lo:hi, 2 * column : 2 * column + 2]
    return np.linalg.norm(player - xy_half["Ball"].xy[lo:hi], axis=1)


def snap_actions(xy_half, actions):
    """Moves every ball action to the frame at which its player is closest to the ball.

    A first pass takes the closest approach within +-5 s of the event time; the median offset is the delay of the
    event clock. A second pass searches +-SEARCH_S around the corrected time.

    Args:
        xy_half: floodlight XY objects of one half.
        actions: Output of _ball_actions.

    Returns:
        The frame per action (None if the player does not come within MAX_SNAP_DIST_M of the ball) and the
        delay of the event clock in seconds.
    """
    n = len(xy_half["Ball"].xy)

    def closest(frame, half_width):
        lo, hi = max(frame - half_width, 0), min(frame + half_width, n)
        if lo >= hi:
            return None, np.inf
        distances = _distance_to_ball(xy_half, team, column, lo, hi)
        if np.isnan(distances).all():
            return None, np.inf
        closest_index = int(np.nanargmin(distances))
        return lo + closest_index, distances[closest_index]

    offsets = []
    for frame, team, column in actions:
        snapped, dist = closest(frame, 5 * FRAMERATE)
        if snapped is not None and dist <= MAX_SNAP_DIST_M:
            offsets.append(snapped - frame)
    delay = int(np.median(offsets)) if offsets else 0

    snapped_frames = []
    for frame, team, column in actions:
        snapped, dist = closest(frame + delay, int(SEARCH_S * FRAMERATE))
        snapped_frames.append(snapped if dist <= MAX_SNAP_DIST_M else None)
    return snapped_frames, delay / FRAMERATE


def control_starts(xy_half, alive):
    """Returns (frame, team) for every start of a spell of clear ball control by one team (tracking only)."""
    ball = xy_half["Ball"].xy
    n = len(ball)
    nearest = {}
    for team in ("Home", "Away"):
        distances = np.linalg.norm(xy_half[team].xy.reshape(n, -1, 2) - ball[:, None, :], axis=2)
        nearest[team] = np.where(np.isnan(distances), np.inf, distances).min(axis=1)
    speed = np.r_[0.0, np.linalg.norm(np.diff(ball, axis=0), axis=1) * FRAMERATE]
    starts = []
    for team, other in (("Home", "Away"), ("Away", "Home")):
        control = (
            alive & (nearest[team] <= CONTROL_DIST_M) & (nearest[other] > CONTROL_FREE_M) & (speed < CONTROL_MAX_SPEED)
        )
        edges = np.diff(np.r_[0, control.astype(int), 0])
        for start, end in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if end - start >= CONTROL_MIN_FRAMES:
                starts.append((int(start), team))
    return starts


def possession_from_events(xy, ballstatus, teamsheets, events, dfl_possession, use_events=True, use_control=False):
    """Possessing team per frame from the ball actions and/or the spells of clear ball control.

    Args:
        xy: floodlight XY objects per half.
        ballstatus: Ball status Code per half.
        teamsheets: Teamsheets per team.
        events: Event data per half and team.
        dfl_possession: Possession Code of the provider per half (for its definitions).
        use_events: Possession changes at the ball actions of the event data.
        use_control: Possession changes at the start of each spell of clear control in the tracking.

    Returns:
        A Code per half (NaN = nobody), and per half the number of actions, the number of possession changes
        used and the delay of the event clock.
    """
    players = _player_columns(teamsheets)
    result, info = {}, {}
    for half in xy:
        definitions = dfl_possession[half].definitions  # code -> "Home" / "Away"
        code_of = {name: code for code, name in definitions.items()}
        alive = np.asarray(ballstatus[half].code) == 1
        n = len(alive)
        actions = _ball_actions(events[half], players)
        snapped, delay_s = snap_actions(xy[half], actions)

        code = np.full(n, np.nan)
        kept = []
        if use_events:
            kept += [(f, team) for f, (_, team, _) in zip(snapped, actions) if f is not None]
        if use_control:
            kept += control_starts(xy[half], alive)
        kept = sorted(kept)
        for (frame, team), (next_frame, _) in zip(kept, kept[1:] + [(n, None)]):
            code[frame:next_frame] = code_of[team]
        code[~alive] = np.nan
        result[half] = Code(code=code, name="ball_possession_events", definitions=definitions, framerate=FRAMERATE)
        info[half] = dict(actions=len(actions), snapped=len(kept), delay_s=delay_s)
    return result, info
