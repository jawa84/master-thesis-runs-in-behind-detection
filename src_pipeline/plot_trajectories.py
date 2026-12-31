"""Pitch plots of the proposed runs in behind: a new match and, for comparison, an annotated match.

One plot per team, first half only, all teams attack to the right. Every line is the path of the runner during one
run, the point is the runner at the start of the run.
    new match: the proposals of the pipeline at the F1 operating point
    annotated match: the held-out proposals (from models trained without this match) over the annotated runs. A blue
        line on an orange band is a found run, a band alone a missed run and a blue line alone a false proposal. An
        annotated run is drawn from its first to its last positive segment (coverIoU labels).

Usage (environment ``discretization``), after run_pipeline.sh <new match> and heldout_proposals.py:
    python plot_trajectories.py [new match] [annotated match]    (default: J03WOY J03WMX)

Output: data/results/pipeline/figures/trajectories_<match>_<home|away>.pdf and .png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from floodlight.core.pitch import Pitch
from floodlight.core.xy import XY
from floodlight.io.dfl import read_position_data_xml
from floodlight.vis.positions import plot_positions, plot_trajectories
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, f"{ROOT}/src_tabular")
sys.path.insert(0, f"{ROOT}/src_features/features")
import config
import run_level

PIPELINE_DIR = ROOT / "data/results/pipeline"
OUT_DIR = PIPELINE_DIR / "figures"
HALF, HALF_NAME = "firstHalf", "first half"
BLUE, ORANGE, INK, GRAY = "#2a78d6", "#d9772b", "#222222", "#a5a5a1"  # proposed, annotated, text, pitch
HEIGHT, TOP, BOTTOM = 5.5, 0.72, 0.70  # figure height, space for the title and the legend [inches]


def load_proposals(match_id, heldout):
    name = "rib_proposals_f1_heldout.csv" if heldout else "rib_proposals_f1.csv"
    runs = pd.read_csv(PIPELINE_DIR / match_id / name)
    return runs[runs.half == HALF].reset_index(drop=True)


def load_annotated_runs(match_id):
    """One row per annotated run, with the frames of its positive segments (coverIoU labels)."""
    segments = pd.read_csv(f"{config.run_data_file('coverIoU')}{match_id}.csv", low_memory=False)
    segments = segments[(segments.half == HALF) & (segments.is_gt == 1)]
    return (
        segments.groupby("gt_ann")
        .agg(
            team_ha=("team_ha", "first"),
            jID=("jID", "first"),
            start_frame=("start_frame", "min"),
            end_frame=("end_frame", "max"),
        )
        .reset_index()
    )


def print_result(match_id, proposals):
    """Found, false and missed runs per team, matched to the annotations as in the evaluation."""
    ann = run_level.load_annotations()
    ann = ann[(ann.match_id == match_id) & (ann.half == HALF)]
    found, _ = run_level.matched_pairs(
        proposals.assign(event_id=proposals.index), ann[run_level.KEY + ["ann_id", "start_frame", "end_frame"]]
    )
    for side, rows in proposals.groupby("team_ha"):
        tp, n = int(rows.index.isin(found).sum()), int((ann.team_ha == side).sum())
        print(
            f"{match_id} {rows.team.iloc[0]}: {len(rows)} proposed, {n} annotated, {tp} found, "
            f"{len(rows) - tp} false proposals, {n - tp} missed"
        )


def load_tracking(match_id):
    """Positions of both teams, rotated so that each attacks to the right, and shirt number -> player column."""

    def find(part):
        return next(Path(config.DATA_DIR).glob(f"*{part}*{match_id}.xml"))

    xy, _, _, sheets, _ = read_position_data_xml(find("positions_raw"), find("matchinformation"))
    teams = {side: xy[HALF][side] for side in ("Home", "Away")}
    mean_x = {side: np.nanmean(team.x[0]) for side, team in teams.items()}  # at kick-off, each team in its own half
    teams[max(mean_x, key=mean_x.get)].rotate(180)
    columns = {
        side: dict(zip(sheets[side].teamsheet.jID.astype(int), sheets[side].teamsheet.xID.astype(int)))
        for side in teams
    }
    return teams, columns


def draw_runs(ax, tracking, runs, color, linewidth, zorder, alpha=1.0):
    """Path and start point of every run."""
    teams, columns = tracking
    for i, run in enumerate(runs.itertuples()):
        k = columns[run.team_ha][int(run.jID)]
        path = XY(
            teams[run.team_ha].xy[int(run.start_frame) : int(run.end_frame) + 1, 2 * k : 2 * k + 2],
            framerate=run_level.FPS,
        )
        plot_trajectories(
            path,
            0,
            len(path),
            ball=False,
            ax=ax,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            solid_capstyle="round",
            zorder=zorder,
        )
        plot_positions(
            path,
            frame=0,
            ball=False,
            ax=ax,
            color=color,
            s=62,
            edgecolor="white",
            linewidth=0.6,
            zorder=zorder + 2 + 0.01 * i,
        )


def plot_team(match_id, side, tracking, proposals, annotated=None):
    """Plot of one team; saves the figure."""
    names = proposals.drop_duplicates("team_ha").set_index("team_ha").team
    fig, ax = plt.subplots(figsize=(6.3, HEIGHT))
    Pitch.from_template("dfl", length=105, width=68, sport="football").plot(ax=ax, color_scheme="bw", linewidth=0.7)
    for artist in [*ax.lines, *ax.patches, *ax.collections]:  # gray pitch lines, so that the runs stand out
        artist.set(color=GRAY)
    proposals = proposals[proposals.team_ha == side]
    handles = [
        Line2D([], [], color=BLUE, lw=1.4, marker="o", ms=6, mec="white", label=f"Predicted runs: ({len(proposals)})")
    ]
    if annotated is not None:
        annotated = annotated[annotated.team_ha == side]
        draw_runs(ax, tracking, annotated, ORANGE, linewidth=4.5, zorder=2, alpha=0.45)
        handles.insert(
            0, Line2D([], [], color=ORANGE, lw=4.5, alpha=0.45, label=f"Ground-truth runs: ({len(annotated)})")
        )
    draw_runs(ax, tracking, proposals, BLUE, linewidth=1.4, zorder=6)
    title = dict(ha="center", va="center", color=INK)
    fig.text(0.5, 1 - 0.19 / HEIGHT, f"{match_id}: {names['Home']} – {names['Away']}", fontweight="bold", **title)
    fig.text(0.5, 1 - 0.50 / HEIGHT, f"Team: {names[side]}, {HALF_NAME}", **title)
    direction = Line2D([], [], color=INK, marker=r"$\rightarrow$", ls="", ms=17, label="Direction of attack")
    ax.set(xlim=(-54.5, 54.5), ylim=(-35.5, 35.5), aspect="equal")
    ax.axis("off")
    for row, y in ((handles, 0.51), ([direction], 0.19)):  # two legend rows
        fig.legend(
            handles=row,
            loc="center",
            bbox_to_anchor=(0.5, y / HEIGHT),
            ncol=len(row),
            frameon=False,
            handlelength=1.6,
            handletextpad=0.5,
            columnspacing=1.2,
            borderpad=0,
        )
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - TOP / HEIGHT, bottom=BOTTOM / HEIGHT)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"trajectories_{match_id}_{side.lower()}.{ext}", dpi=200)
    plt.close(fig)


def main(new_match="J03WOY", annotated_match="J03WMX"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 15, "pdf.fonttype": 42})
    proposals = load_proposals(new_match, heldout=False)
    print(f"{new_match}: {proposals.groupby('team').size().to_dict()} proposed runs")
    tracking = load_tracking(new_match)
    for side in ("Home", "Away"):
        plot_team(new_match, side, tracking, proposals)

    proposals = load_proposals(annotated_match, heldout=True)
    print_result(annotated_match, proposals)
    annotated = load_annotated_runs(annotated_match)
    tracking = load_tracking(annotated_match)
    for side in ("Home", "Away"):
        plot_team(annotated_match, side, tracking, proposals, annotated)
    print(f"saved {OUT_DIR}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
