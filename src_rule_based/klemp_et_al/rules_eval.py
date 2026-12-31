"""Evaluation of the rule sets (rules_lowestfn.py, rules_highestprec.py).

A rule set is applied to the segments of each ground-truth matching and evaluated after every rule, at segment
level and at run level (run_level.py). At segment level, overlap counts every positive segment as one unit. For
argmaxIoU and coverIoU, segments with gt_ignore = 1 count neither as TP nor as FP, recall counts annotations
(gt_ann) and precision counts positive segments among the kept segments that are not ignored.

The segments kept by the last rule and one metrics table (matching x rule x level) are saved.
"""

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{PROJECT_ROOT}/src_tabular")
import run_level

GT_MATCHINGS = ("overlap", "argmaxIoU", "coverIoU")
FEATURES_DIR = f"{PROJECT_ROOT}/data/results/features/merged"


def eval_file(matching):
    return os.path.join(FEATURES_DIR, f"{matching}_runData_allMatches_allFeatures_matchHalfsShorten.csv")


def load_runs(matching):
    return pd.read_csv(eval_file(matching), low_memory=False, dtype={"gt_ann": str})


def label_mask(df):
    """Boolean mask of the rows that are not ignored."""
    if "gt_ignore" in df:
        return (df["gt_ignore"].fillna(0) == 0).to_numpy()
    return np.ones(len(df), dtype=bool)


def gt_units(df):
    """Number of ground-truth units: annotations if gt_ann exists, else positive rows (as xgboost_classifier)."""
    positive = df[(df["is_gt"] == 1) & label_mask(df)]
    return int(positive["gt_ann"].nunique()) if "gt_ann" in df else int(len(positive))


def _scores(tp, fp, gt, positive=None):
    """FN, precision, recall and F1.

    Args:
        tp: Ground-truth units found.
        fp: False detections.
        gt: All ground-truth units.
        positive: Positive detections for the precision, if they differ from tp (coverIoU).
    """
    positive = tp if positive is None else positive
    precision = positive / (positive + fp) if positive + fp else 0.0
    recall = tp / gt if gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(fn=gt - tp, precision=precision, recall=recall, f1=f1)


def segment_metrics(kept, gt_total):
    """Segment-level metrics of the kept segments.

    Args:
        kept: Segments kept by the rules.
        gt_total: Ground-truth units of the whole table.

    Returns:
        Dict with the counts and scores; TP = ground-truth units found, precision = positive segments among the
        kept segments that count.
    """
    counted = label_mask(kept)
    positive = int(kept["is_gt"].to_numpy()[counted].sum())
    fp = int(counted.sum()) - positive
    tp = gt_units(kept)
    return dict(
        level="segment",
        kept=len(kept),
        ignored=int((~counted).sum()),
        tp=tp,
        fp=fp,
        gt=gt_total,
        **_scores(tp, fp, gt_total, positive),
    )


def run_metrics(kept, annotations):
    """Run-level metrics of the kept segments (main setting of run_level.py)."""
    result = run_level.evaluate(kept.assign(score=1.0), annotations)
    return dict(
        level="run",
        kept=result["events"],
        ignored=0,
        tp=result["tp"],
        fp=result["fp"],
        gt=result["annotations"],
        **_scores(result["tp"], result["fp"], result["annotations"]),
    )


def _print_metrics(rule, seg, run):
    ign = f" ignored={seg['ignored']:6d}" if seg["ignored"] else ""
    print(
        f"  {rule:<12s} segments: kept={seg['kept']:6d}{ign} TP={seg['tp']:3d} FP={seg['fp']:6d} "
        f"FN={seg['fn']:3d}/{seg['gt']} P={seg['precision']:.4f} R={seg['recall']:.4f} F1={seg['f1']:.4f}"
        f"  |  runs: events={run['kept']:6d} TP={run['tp']:3d} FN={run['fn']:3d}/{run['gt']} "
        f"P={run['precision']:.4f} R={run['recall']:.4f} F1={run['f1']:.4f}"
    )


def evaluate_rules(rules, matching, annotations):
    """Applies the rules in order and prints the metrics after each rule.

    Args:
        rules: List of (name, filter function).
        matching: Ground-truth matching of the segment labels.
        annotations: Output of run_level.load_annotations.

    Returns:
        The segments kept by the last rule and the metric rows.
    """
    runs = load_runs(matching)
    gt_total = gt_units(runs)
    unit = "annotations" if "gt_ann" in runs else "positive segments"
    print(
        f"\n=== {matching}: {len(runs)} segments, {gt_total} GT ({unit}), "
        f"{int((~label_mask(runs)).sum())} ignored; run level against {len(annotations)} annotations"
    )
    rows = []
    kept = runs
    for name, rule in [("all", lambda df: df)] + list(rules):
        kept = rule(kept)
        seg, run = segment_metrics(kept, gt_total), run_metrics(kept, annotations)
        _print_metrics(name, seg, run)
        rows += [dict(matching=matching, rule=name, **seg), dict(matching=matching, rule=name, **run)]
    return kept, rows


def run_all(rules, matchings, candidates_path, metrics_path):
    """Applies the rule set to every matching and saves the kept segments and the metrics.

    Args:
        rules: List of (name, filter function).
        matchings: Ground-truth matchings to evaluate.
        candidates_path: Function matching -> output file of the segments kept by the last rule.
        metrics_path: Output file of the metrics.

    Returns:
        The metrics table.
    """
    annotations = run_level.load_annotations()
    all_rows = []
    for matching in matchings:
        kept, rows = evaluate_rules(rules, matching, annotations)
        path = candidates_path(matching)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        kept.to_csv(path, index=False)
        print(f"  -> {len(kept)} segments saved to {path}")
        all_rows += rows
    metrics = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    metrics.round(4).to_csv(metrics_path, index=False)
    print(f"\nMetrics saved to {metrics_path}")
    final = metrics[metrics.rule == metrics.rule.iloc[-1]]
    print("\nFinal rule, per matching:")
    print(
        final[["matching", "level", "kept", "tp", "fp", "fn", "gt", "precision", "recall", "f1"]]
        .round(4)
        .to_string(index=False)
    )
    return metrics


def parse_matchings(argv):
    matchings = argv or list(GT_MATCHINGS)
    unknown = set(matchings) - set(GT_MATCHINGS)
    if unknown:
        raise SystemExit(f"Unknown matching(s) {sorted(unknown)}; choose from {GT_MATCHINGS}")
    return matchings
