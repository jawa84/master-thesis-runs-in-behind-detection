"""How the discretization cuts the annotated runs in behind.

Usage (environment ``discretization``):
    python discretization_cuts.py
"""

import glob
import os
import sys

import floodlight.io.dfl as dfl
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_tabular")
import run_level

DATA = f"{REPO_ROOT}/data/datasets/data_idsse"
SEG = f"{REPO_ROOT}/data/results/features/merged/coverIoU_runData_allMatches_allFeatures_matchHalfsShorten.csv"
OUT = f"{REPO_ROOT}/data/results/rules/analysis/discretization_cuts.csv"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
FPS = 25


def speeds(match):
    """Speed (km/h) per frame of every player of a match, keyed by (half, team, jersey number)."""
    xy, _, _, ts, _ = dfl.read_position_data_xml(
        glob.glob(f"{DATA}/DFL_04_03_positions_raw_observed_*{match}.xml")[0],
        glob.glob(f"{DATA}/DFL_02_01_matchinformation_*{match}.xml")[0],
    )
    out = {}
    for half, teams in xy.items():
        for side in ("Home", "Away"):
            sheet = ts[side].teamsheet
            arr = teams[side].xy
            for jid, xid in zip(sheet.jID, sheet.xID):
                positions = arr[:, 2 * int(xid) : 2 * int(xid) + 2]
                positions = pd.DataFrame(positions).rolling(5, center=True, min_periods=1).mean().to_numpy()
                out[(half, side, int(jid))] = np.linalg.norm(np.gradient(positions, axis=0), axis=1) * FPS * 3.6
    return out


ann = run_level.load_annotations()
seg = pd.read_csv(SEG, usecols=["match_id", "half", "team_ha", "jID", "start_frame", "end_frame"], low_memory=False)
rows = []
for match, match_ann in ann.groupby("match_id"):
    match_speeds = speeds(match)
    match_segments = seg[seg.match_id == match]
    for a in match_ann.itertuples():
        v = match_speeds[(a.half, a.team_ha, int(a.jID))]
        overlapping = match_segments[
            (match_segments.half == a.half)
            & (match_segments.team_ha == a.team_ha)
            & (match_segments.jID == a.jID)
            & (match_segments.end_frame >= a.start_frame)
            & (match_segments.start_frame <= a.end_frame)
        ].sort_values("start_frame")
        frames = np.arange(a.start_frame, a.end_frame + 1)
        covered = np.zeros(len(frames), bool)
        for segment in overlapping.itertuples():
            covered |= (frames >= segment.start_frame) & (frames <= segment.end_frame)
        peak = np.nanmax(v[a.start_frame : a.end_frame + 1])
        cuts = [int(x) for x in overlapping.start_frame.iloc[1:] if a.start_frame < x < a.end_frame]
        row = dict(
            match_id=match,
            half=a.half,
            team_ha=a.team_ha,
            jID=a.jID,
            ann_id=a.ann_id,
            ann_dur_s=(a.end_frame - a.start_frame) / FPS,
            n_segments=len(overlapping),
            coverage=covered.mean(),
            peak_kmh=peak,
            v_ann_start=v[a.start_frame],
            n_cuts_inside=len(cuts),
            v_cut_min_rel=min(v[c] for c in cuts) / peak if cuts else np.nan,
        )
        if len(overlapping):
            first = overlapping.iloc[0]
            row.update(
                start_offset_s=(first.start_frame - a.start_frame) / FPS,
                v_seg_start=v[int(first.start_frame)],
                end_offset_s=(overlapping.end_frame.iloc[-1] - a.end_frame) / FPS,
            )
        rows.append(row)
    print(match, "done", flush=True)

d = pd.DataFrame(rows)
d["v_ann_start_rel"] = d.v_ann_start / d.peak_kmh
d["v_seg_start_rel"] = d.v_seg_start / d.peak_kmh
d.to_csv(OUT, index=False)


def median_iqr(s):
    return f"median {s.median():.2f}, IQR {s.quantile(0.25):.2f}-{s.quantile(0.75):.2f}"


print(f"\nannotations {len(d)}; with >= 1 segment {(d.n_segments > 0).sum()}")
print("segments per annotation:", d.n_segments.value_counts().sort_index().to_dict())
print("annotations split (cut inside the annotation):", f"{(d.n_cuts_inside > 0).mean():.3f}")
print(
    "coverage of the annotation by segments:",
    median_iqr(d.coverage),
    "; fully covered",
    f"{(d.coverage == 1).mean():.3f}",
)
print(
    "start offset segment - annotation (s):",
    median_iqr(d.start_offset_s),
    "; segment starts earlier",
    f"{(d.start_offset_s < 0).mean():.3f}",
)
print("end offset (s):", median_iqr(d.end_offset_s))
print("speed at segment start (km/h):", median_iqr(d.v_seg_start), "; rel. to peak", median_iqr(d.v_seg_start_rel))
print("speed at annotated start (km/h):", median_iqr(d.v_ann_start), "; rel. to peak", median_iqr(d.v_ann_start_rel))
print(
    "annotated start already >= 50 % of peak:",
    f"{(d.v_ann_start_rel >= 0.5).mean():.3f}",
    "; segment start >= 50 % of peak:",
    f"{(d.v_seg_start_rel >= 0.5).mean():.3f}",
)
print(
    "lowest speed at an internal cut rel. to peak:",
    median_iqr(d.v_cut_min_rel.dropna()),
    "; cuts at >= 70 % of peak (mid-run, not a real slowdown):",
    f"{(d.v_cut_min_rel >= 0.7).mean():.3f} of split annotations",
)
