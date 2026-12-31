"""Results per match: found runs, missed runs, precision and the temporal alignment of the matched events.

Usage (environment ``xgboost``):
    python per_match_alignment.py
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
sys.argv = [sys.argv[0], "0.83"]
import highestprec_search
import run_level

FPS = run_level.FPS
RULE_OUTPUTS = {
    "lowestFN": f"{REPO_ROOT}/src_rule_based/klemp_et_al/coverIoU/runs_behind_klemp_merged_influence.csv",
    "highestPrec": f"{REPO_ROOT}/data/results/rules/highestPrec/coverIoU/runs_behind_klemp_highestPrec.csv",
}
pd.set_option("display.width", 220)


def matched(events, ann):
    """Greedy one-to-one pairs with IoU and offsets in seconds (> 0: detection later than the annotation)."""
    pairs = events.merge(ann, on=run_level.KEY, suffixes=("", "_ann"))
    inter = (
        np.minimum(pairs.end_frame, pairs.end_frame_ann) - np.maximum(pairs.start_frame, pairs.start_frame_ann)
    ).clip(lower=0)
    union = (pairs.end_frame - pairs.start_frame) + (pairs.end_frame_ann - pairs.start_frame_ann) - inter
    pairs["iou"] = inter / union
    pairs = pairs[inter > 0].sort_values("iou", ascending=False)
    used_e, used_a, rows = set(), set(), []
    for pair in pairs.itertuples():
        if pair.event_id not in used_e and pair.ann_id not in used_a:
            used_e.add(pair.event_id)
            used_a.add(pair.ann_id)
            rows.append(pair)
    out = pd.DataFrame(rows)
    out["start_off_s"] = (out.start_frame - out.start_frame_ann) / FPS
    out["end_off_s"] = (out.end_frame - out.end_frame_ann) / FPS
    return out


def per_match(kept, ann):
    """Table per match and in total, and the p-value of a chi-square test of equal miss rates across matches."""
    events = run_level.merge_events(kept.assign(score=1.0))
    pairs = matched(events, ann)
    rows = []
    for match in sorted(ann.match_id.unique()):
        a, e, p = ann[ann.match_id == match], events[events.match_id == match], pairs[pairs.match_id == match]
        rows.append(
            dict(
                match=match,
                annotations=len(a),
                found=len(p),
                fn=len(a) - len(p),
                events=len(e),
                recall=len(p) / len(a),
                precision=len(p) / max(len(e), 1),
                iou_median=p.iou.median(),
                iou_mean=p.iou.mean(),
                start_mae_s=p.start_off_s.abs().mean(),
                start_rmse_s=np.sqrt((p.start_off_s**2).mean()),
                start_bias_s=p.start_off_s.mean(),
                end_mae_s=p.end_off_s.abs().mean(),
                end_rmse_s=np.sqrt((p.end_off_s**2).mean()),
                end_bias_s=p.end_off_s.mean(),
            )
        )
    t = pd.DataFrame(rows)
    tot = dict(
        match="all",
        annotations=len(ann),
        found=len(pairs),
        fn=len(ann) - len(pairs),
        events=len(events),
        recall=len(pairs) / len(ann),
        precision=len(pairs) / len(events),
        iou_median=pairs.iou.median(),
        iou_mean=pairs.iou.mean(),
        start_mae_s=pairs.start_off_s.abs().mean(),
        start_rmse_s=np.sqrt((pairs.start_off_s**2).mean()),
        start_bias_s=pairs.start_off_s.mean(),
        end_mae_s=pairs.end_off_s.abs().mean(),
        end_rmse_s=np.sqrt((pairs.end_off_s**2).mean()),
        end_bias_s=pairs.end_off_s.mean(),
    )
    t = pd.concat([t, pd.DataFrame([tot])], ignore_index=True)
    table = t[t.match != "all"][["found", "fn"]].to_numpy()
    chi2, p, dof, _ = chi2_contingency(table)
    return t.round(3), p


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    ann = run_level.load_annotations()
    print("annotation duration (s) per match:")
    d = (ann.end_frame - ann.start_frame) / FPS
    print(d.groupby(ann.match_id).describe()[["count", "mean", "50%", "min", "max"]].round(2).to_string())
    for label, path in RULE_OUTPUTS.items():
        kept = pd.read_csv(path, low_memory=False)
        t, p = per_match(kept, ann)
        print(
            f"\n===== {label} (final rules, in-sample)\n{t.to_string(index=False)}\n"
            f"chi-square test, FN share equal across matches: p = {p:.3f}"
        )

    # Held-out per fold for highestPrec: rules chosen on the other three matches.
    base = highestprec_search.BASE
    matches = sorted(base.match_id.unique())
    with ProcessPoolExecutor(max_workers=len(matches)) as pool:
        fits = dict(pool.map(highestprec_search.search_fold, matches))
    parts = []
    for match in matches:
        d_rules, r_rules = fits[match]
        test = base[base.match_id == match].reset_index(drop=True)
        parts.append(test[highestprec_search.apply(test, [n for n, _ in d_rules + r_rules])])
    t, p = per_match(pd.concat(parts), ann)
    t["f1"] = (2 * t.recall * t.precision / (t.recall + t.precision)).round(3)
    print(
        f"\n===== highestPrec held-out per fold (search, training floor 0.83)\n{t.to_string(index=False)}\n"
        f"chi-square test, FN share equal across matches: p = {p:.3f}"
    )
    folds = t[t.match != "all"]
    print(
        "per-fold mean +- SD:",
        {c: f"{folds[c].mean():.3f} +- {folds[c].std(ddof=1):.3f}" for c in ("precision", "recall", "f1")},
    )
