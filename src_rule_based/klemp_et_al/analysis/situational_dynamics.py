"""Situational dynamics of the definition: distance to the goal line and length of the run.

Usage (environment ``xgboost``):
    python situational_dynamics.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import rules_eval
import rules_highestprec as hp
import rules_lowestfn as lf
import run_level
from rule_influence import conditions

pd.set_option("display.width", 250)
OUT = f"{REPO_ROOT}/data/results/rules/analysis/situational_dynamics_"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
DYN = ("def dynamic: fast | slow (peak speed x line gap)", "def distance: distance_m >= 2.5")

df = rules_eval.load_runs("coverIoU")
for c in ("crossed_line", "beyond_line_end"):
    df[c] = df[c].astype(str).str.lower().eq("true")
df["goal_line_gain_m"] = df.start_goalLine_distance_m - df.end_goalLine_distance_m
ann = run_level.load_annotations()
gt = (df.is_gt == 1).to_numpy() & rules_eval.label_mask(df)

print("== Part 1: end closer to the goal line")
ok = df[["longitudinal_displacement_m", "goal_line_gain_m"]].dropna()
print(
    f"corr(longitudinal, start-end goal-line distance) = {ok.corr().iloc[0, 1]:.4f}; "
    f"max |diff| = {(ok.iloc[:, 0] - ok.iloc[:, 1]).abs().max():.3f} m"
)
print(
    f"GT segments with goal-line gain > 0: {(df.goal_line_gain_m[gt] > 0).mean():.3f}, > 1.5 m: "
    f"{(df.goal_line_gain_m[gt] > 1.5).mean():.3f}"
)

print("\n== Part 2: segments passing all rules except the dynamic branch and the distance rule (coverIoU labels)")
BINS = [0, 20, 30, 40, 55, 120]
for label, mod, high in (("lowestFN", lf, False), ("highestPrec", hp, True)):
    conds = conditions(df, mod, high)
    base = np.logical_and.reduce([v for k, v in conds.items() if k not in DYN])
    d = df[base].copy()
    d["pos"] = gt[base]
    d["goal_bin"] = pd.cut(d.start_goalLine_distance_m, BINS)
    t = (
        d.groupby(["goal_bin", "pos"], observed=True)
        .agg(
            n=("pos", "size"),
            peak_kmh_med=("peak_velocity", "median"),
            dist_med=("distance_m", "median"),
            dist_q10=("distance_m", lambda s: s.quantile(0.1)),
            dur_med=("duration_s", "median"),
            line_gap_med=("line_gap_min_m", "median"),
        )
        .round(2)
    )
    print(f"\n-- {label}: {base.sum()} segments, {d.pos.sum()} GT; start goal-line distance bins (m)")
    print(t.to_string())
    print(
        "Spearman within GT: start goal-line distance vs distance_m "
        f"{d[d.pos][['start_goalLine_distance_m', 'distance_m']].corr('spearman').iloc[0, 1]:.3f}, vs peak speed "
        f"{d[d.pos][['start_goalLine_distance_m', 'peak_velocity']].corr('spearman').iloc[0, 1]:.3f}, vs line gap "
        f"{d[d.pos][['start_goalLine_distance_m', 'line_gap_min_m']].corr('spearman').iloc[0, 1]:.3f}"
    )
    t.to_csv(f"{OUT}bins_{label}.csv")

print("\n== Part 3: candidate rules on top of the full rule set (run level, in-sample)")
far = lambda g: df.start_goalLine_distance_m > g  # noqa: E731
CANDIDATES = {"none (current)": lambda: np.ones(len(df), bool)}
for g in (30, 40, 50):
    for L in (4, 6, 8, 10):
        CANDIDATES[f"run length: distance_m >= {L} if start goal-line dist > {g}"] = lambda g=g, L=L: (
            ~far(g) | (df.distance_m >= L)
        ).to_numpy()
    for v in (21, 23, 25):
        CANDIDATES[f"speed: peak >= {v} km/h if start goal-line dist > {g}"] = lambda g=g, v=v: (
            ~far(g) | (df.peak_velocity >= v)
        ).to_numpy()
    CANDIDATES[f"slow branch only if min goal-line dist <= {g}"] = lambda g=g: (
        (df.peak_velocity >= hp.FAST_MIN_PEAK_KMH) | (df.min_goalLine_distance_m <= g)
    ).to_numpy()
for k in (3, 5, 8):
    CANDIDATES[f"goal-line gain >= {k} m"] = lambda k=k: (df.goal_line_gain_m >= k).to_numpy()
for g in (50, 60, 70):
    CANDIDATES[f"end goal-line dist <= {g} m"] = lambda g=g: (df.end_goalLine_distance_m <= g).to_numpy()

for label, mod, high in (("lowestFN", lf, False), ("highestPrec", hp, True)):
    full = np.logical_and.reduce(list(conditions(df, mod, high).values()))
    rows = []
    for name, f in CANDIDATES.items():
        r = rules_eval.run_metrics(df[full & np.nan_to_num(f(), nan=False).astype(bool)], ann)
        rows.append(
            dict(
                candidate=name,
                events=r["kept"],
                tp=r["tp"],
                fp=r["fp"],
                precision=r["precision"],
                recall=r["recall"],
                f1=r["f1"],
            )
        )
    t = pd.DataFrame(rows)
    ref = t.iloc[0]
    t["d_events"] = t.events - ref.events
    t["runs_lost"] = ref.tp - t.tp
    t["d_f1"] = t.f1 - ref.f1
    t = t.round(4)
    print(f"\n-- {label}")
    print(t.sort_values("d_f1" if high else "d_events", ascending=not high).to_string(index=False))
    t.to_csv(f"{OUT}candidates_{label}.csv", index=False)
