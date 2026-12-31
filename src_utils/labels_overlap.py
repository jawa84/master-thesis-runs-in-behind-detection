"""Labelling "overlap": one-to-one matching of segments and annotations by their start and end times.

A segment is a candidate for an annotation of the same player (team, jersey number, half) if the two overlap or
lie at most ``tol`` frames apart. Candidates are sorted by the summed difference of start and end frames. If the
two best candidates of an annotation start less than 10 frames apart, the one with the smaller overlap with the
annotation is dropped. Then every annotation and every segment is matched at most once, best candidates first.

relabel_gt.py calls ``overlap_matching`` for each match.
"""


def overlap_matching(df_gt, df_runs, tol=25):
    """Labels the segments of one match with the overlap matching.

    Args:
        df_gt: Annotations of the match (team, player_jid, half, start_frame, end_frame).
        df_runs: Segments of the match (team_ha, jID, half, start_frame, end_frame).
        tol: Largest gap in frames between a segment and an annotation that still makes a candidate.

    Returns:
        A copy of ``df_runs`` with ``is_gt`` = 1 for the matched segments, else 0.
    """
    df_runs = df_runs.copy()
    df_runs["is_gt"] = 0
    candidates = []
    for pi, prow in df_runs.iterrows():
        for gi, grow in df_gt.iterrows():
            if (
                prow["team_ha"] == grow["team"]
                and int(prow["jID"]) == int(grow["player_jid"])
                and prow["half"] == grow["half"]
                and prow["start_frame"] <= grow["end_frame"] + tol
                and grow["start_frame"] <= prow["end_frame"] + tol
            ):
                delta_start = abs(prow["start_frame"] - grow["start_frame"])
                delta_end = abs(prow["end_frame"] - grow["end_frame"])
                overlap = max(
                    0, min(prow["end_frame"], grow["end_frame"]) - max(prow["start_frame"], grow["start_frame"])
                )
                candidates.append((delta_start + delta_end, delta_start, delta_end, pi, gi, overlap))

    candidates_by_player = {}
    for candidate in candidates:
        prow = df_runs.loc[candidate[3]]
        player = (prow["team_ha"], int(prow["jID"]), prow["half"])
        candidates_by_player.setdefault(player, []).append(candidate)

    for player_candidates in candidates_by_player.values():
        candidates_by_gt = {}
        for candidate in player_candidates:
            candidates_by_gt.setdefault(candidate[4], []).append(candidate)
        filtered_candidates = []
        for gt_candidates in candidates_by_gt.values():
            gt_candidates.sort()
            if len(gt_candidates) >= 2:
                first, second = gt_candidates[0], gt_candidates[1]
                if abs(first[1] - second[1]) < 10:  # similar start: keep the larger overlap
                    gt_candidates.pop(0 if first[5] < second[5] else 1)
            filtered_candidates.extend(gt_candidates)

        filtered_candidates.sort()
        used_pred, used_gt = set(), set()
        for _, _, _, pi, gi, _ in filtered_candidates:
            if pi in used_pred or gi in used_gt:
                continue
            used_pred.add(pi)
            used_gt.add(gi)
            df_runs.loc[pi, "is_gt"] = 1
    return df_runs
