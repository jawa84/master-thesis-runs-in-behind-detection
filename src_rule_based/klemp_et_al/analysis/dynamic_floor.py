"""Stricter speed rules on top of the standalone rules (highestPrec), at different recall floors, held-out.

Usage (environment ``xgboost``):
    python dynamic_floor.py
"""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import highestprec_search
import rules_eval
import run_level

d, ann = highestprec_search.BASE, run_level.load_annotations()
ov = (d.n_opp_passed >= 1) | d.crossed_line | d.beyond_line_end
# The rules of highestPrec that are not part of the pre-filter.
CURRENT = (
    (d.peak_metaPowerWkg >= 57)
    & (d.ball_near_frac_run < 0.5)
    & (d.poss_frac_run_hyb >= 0.3)
    & (ov | (d.line_retreat_m >= 2))
    & d.third_end.isin(["M", "A"])
).to_numpy()
VARIANTS = [
    (fv, fg, sv, sg)
    for fv in (19, 20, 21, 22, 23)
    for fg in (30, 25, 20, 15, 10)
    for sv in (17, 18, 19)
    for sg in (4, 3, 2, 1)
]
DYN = {
    v: (
        (
            ((d.peak_velocity >= v[0]) & (d.line_gap_min_m <= v[1]))
            | ((d.peak_velocity >= v[2]) & (d.line_gap_min_m <= v[3]))
        ).to_numpy()
    )
    for v in VARIANTS
}

print("== merged event duration after the rules (s)")
for name, mask in (("lowestFN", np.ones(len(d), bool)), ("highestPrec", CURRENT)):
    events = run_level.merge_events(d[mask].assign(score=1.0))
    duration = (events.end_frame - events.start_frame) / run_level.FPS
    print(
        f"{name}: {len(events)} events, duration median {duration.median():.2f}, p90 {duration.quantile(0.9):.2f}, "
        f"max {duration.max():.2f}, > 8 s: {(duration > 8).sum()}, segments per event max "
        f"{events.n_segments.max()}, mean {events.n_segments.mean():.2f}"
    )
ann_duration = (ann.end_frame - ann.start_frame) / run_level.FPS
print(
    f"annotations: median {ann_duration.median():.2f}, p90 {ann_duration.quantile(0.9):.2f}, "
    f"max {ann_duration.max():.2f}"
)

rows = []
base = rules_eval.run_metrics(d[CURRENT], ann)
rows.append(dict(floor="current rules", **{k: base[k] for k in ("kept", "tp", "fn", "precision", "recall", "f1")}))
for floor in (0.83, 0.80, 0.78, 0.75, 0.70):
    parts, picks = [], []
    for match in sorted(d.match_id.unique()):
        tr = (d.match_id != match).to_numpy()
        a_tr = ann[ann.match_id != match]
        best = None
        for variant, variant_mask in DYN.items():
            metrics = rules_eval.run_metrics(d[CURRENT & variant_mask & tr], a_tr)
            if metrics["recall"] >= floor and (best is None or metrics["f1"] > best[1]):
                best = (variant, metrics["f1"])
        base_tr = rules_eval.run_metrics(d[CURRENT & tr], a_tr)
        if best is None or best[1] <= base_tr["f1"]:
            picks.append(None)
            parts.append(d[CURRENT & ~tr])
        else:
            picks.append(best[0])
            parts.append(d[CURRENT & DYN[best[0]] & ~tr])
    metrics = rules_eval.run_metrics(pd.concat(parts), ann)
    rows.append(
        dict(
            floor=f"held-out, training floor {floor}",
            **{k: metrics[k] for k in ("kept", "tp", "fn", "precision", "recall", "f1")},
            picks=picks,
        )
    )
print("\n== current rules + stricter dynamic variant chosen per fold (held-out, pooled)")
print(pd.DataFrame(rows).round(4).to_string(index=False))
