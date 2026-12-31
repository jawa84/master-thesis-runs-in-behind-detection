"""Thresholds on end_teammates_within_10m and filters on missing density values, on the output of both rule sets.

Usage (environment ``xgboost``):
    python teammates_nan_analysis.py
"""

import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import rules_eval
import run_level

MATCHING = "coverIoU"
RULE_OUTPUTS = {
    "lowestFN": f"{REPO_ROOT}/src_rule_based/klemp_et_al/{MATCHING}/runs_behind_klemp_merged_influence.csv",
    "highestPrec": f"{REPO_ROOT}/data/results/rules/highestPrec/{MATCHING}/runs_behind_klemp_highestPrec.csv",
}
NAN_COLS = ["start_mean_opponent_distance_within_10m_m", "end_mean_opponent_distance_within_10m_m"]

annotations = run_level.load_annotations()
gt_total = rules_eval.gt_units(rules_eval.load_runs(MATCHING)[["is_gt", "gt_ignore", "gt_ann"]])


def row(name, kept):
    """Segment- and run-level metrics of one variant."""
    seg = rules_eval.segment_metrics(kept, gt_total)
    run = rules_eval.run_metrics(kept, annotations)
    return dict(
        variant=name,
        seg_kept=seg["kept"],
        seg_fn=seg["fn"],
        seg_prec=seg["precision"],
        events=run["kept"],
        tp=run["tp"],
        fp=run["fp"],
        fn=run["fn"],
        precision=run["precision"],
        recall=run["recall"],
        f1=run["f1"],
    )


for label, path in RULE_OUTPUTS.items():
    df = pd.read_csv(path, low_memory=False, dtype={"gt_ann": str})
    print(f"\n===== {label}: {len(df)} segments")
    counted = rules_eval.label_mask(df)
    gt = df[counted & (df.is_gt == 1)]
    print(
        "end_teammates_within_10m among GT segments:", gt.end_teammates_within_10m.value_counts().sort_index().to_dict()
    )
    print(
        "                         among non-GT     :",
        df[counted & (df.is_gt == 0)].end_teammates_within_10m.value_counts().sort_index().to_dict(),
    )
    for column in NAN_COLS:
        print(f"NaN {column}: all {df[column].isna().sum()}, GT segments {gt[column].isna().sum()}")

    rows = [row("none", df)]
    for threshold in range(0, 5):
        rows.append(row(f"teammates <= {threshold}", df[df.end_teammates_within_10m <= threshold]))
    for name, mask in [
        ("drop NaN start", df[NAN_COLS[0]].notna()),
        ("drop NaN end", df[NAN_COLS[1]].notna()),
        ("drop NaN start or end", df[NAN_COLS].notna().all(axis=1)),
        ("drop NaN start and end", df[NAN_COLS].notna().any(axis=1)),
    ]:
        rows.append(row(name, df[mask]))
        rows.append(row(f"teammates <= 2 + {name}", df[mask & (df.end_teammates_within_10m <= 2)]))
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    # Leave-one-match-out: on the three training matches, the smallest threshold that loses no further run.
    print("LOMO (threshold chosen on 3 matches, applied to the held-out match):")
    kept_parts = []
    for match in sorted(df.match_id.unique()):
        train, test = df[df.match_id != match], df[df.match_id == match]
        ann_train = annotations[annotations.match_id != match]
        base_fn = rules_eval.run_metrics(train, ann_train)["fn"]
        threshold = next(
            t
            for t in range(0, 12)
            if rules_eval.run_metrics(train[train.end_teammates_within_10m <= t], ann_train)["fn"] <= base_fn
        )
        kept_parts.append(test[test.end_teammates_within_10m <= threshold])
        print(f"  {match}: threshold = {threshold}")
    print("  held-out:", row("LOMO", pd.concat(kept_parts)))
