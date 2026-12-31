"""Variants of the ball-alive rule for both rule sets, run level.

Usage (environment ``discretization``):
    python ball_alive_variants.py
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import floodlight.io.dfl as dfl
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import rules_eval
import rules_highestprec
import rules_lowestfn
import run_level
from rule_influence import conditions

DATA = f"{REPO_ROOT}/data/datasets/data_idsse"
FPS = 25
WINDOWS_S = (1.5, 2.0)


def ball_status(match):
    pos = glob.glob(f"{DATA}/DFL_04_03_positions_raw_observed_*{match}.xml")[0]
    info = glob.glob(f"{DATA}/DFL_02_01_matchinformation_*{match}.xml")[0]
    _, _, ballstatus, _, _ = dfl.read_position_data_xml(pos, info)
    return match, {half: np.asarray(code.code) for half, code in ballstatus.items()}


def alive_in_first(df, status, seconds):
    """True for segments in which the ball is alive at some frame of their first ``seconds``."""
    out = np.zeros(len(df), dtype=bool)
    n_frames = int(seconds * FPS)
    for i, (match, half, start, end) in enumerate(zip(df.match_id, df.half, df.start_frame, df.end_frame)):
        stop = min(int(end), int(start) + n_frames - 1)
        out[i] = np.any(status[match][half][int(start) : stop + 1] == 1)
    return out


if __name__ == "__main__":
    df = rules_eval.load_runs("coverIoU")
    for c in ("crossed_line", "beyond_line_end"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    with ProcessPoolExecutor(max_workers=4) as pool:
        status = dict(pool.map(ball_status, sorted(df.match_id.unique())))
    check = np.array([status[m][h][int(s)] == 1 for m, h, s in zip(df.match_id, df.half, df.start_frame)])
    print(
        "check: ball status at start frame equals ball_alive_start in "
        f"{np.mean(check == (df.ball_alive_start == 1)):.4f} of segments"
    )
    variants = {"alive at start (current)": (df.ball_alive_start == 1).to_numpy()}
    for seconds in WINDOWS_S:
        variants[f"alive somewhere in the first {seconds} s"] = alive_in_first(df, status, seconds)
    variants["alive somewhere in the run"] = (df.alive_frac_run > 0).to_numpy()

    ann = run_level.load_annotations()
    print(f"annotations: {len(ann)}")
    for label, mod, high in (("lowestFN", rules_lowestfn, False), ("highestPrec", rules_highestprec, True)):
        conds = conditions(df, mod, high)
        others = np.logical_and.reduce([v for k, v in conds.items() if k != "pre: ball alive at start"])
        rows = []
        for name, alive in variants.items():
            kept = df[others & alive]
            metrics = rules_eval.run_metrics(kept, ann)
            events = run_level.merge_events(kept.assign(score=1.0))
            _, found = run_level.match_events(events, ann)
            lost = ann[~ann.ann_id.isin(found)]
            rows.append(
                dict(
                    variant=name,
                    segments=len(kept),
                    events=metrics["kept"],
                    tp=metrics["tp"],
                    fp=metrics["fp"],
                    fn=metrics["fn"],
                    precision=metrics["precision"],
                    recall=metrics["recall"],
                    f1=metrics["f1"],
                    sane_found=not (
                        (lost.match_id == "J03WMX")
                        & (lost.jID == 10)
                        & (lost.half == "secondHalf")
                        & (lost.start_frame == 41729)
                    ).any(),
                )
            )
        print(f"\n== {label}")
        print(pd.DataFrame(rows).round(4).to_string(index=False))
