"""Evaluates the baseline of Forcher et al. at run level, in the same way as the rules and models.

Detections of one player at most 0.5 s apart are merged and matched one-to-one to the annotations by any overlap,
and by IoU >= 0.3 and >= 0.5 (run_level.evaluate). The second half of J03WQQ is left out. The thresholds come from
the paper and are not tuned on the labels.

Usage (environment ``xgboost``), after forcher_rules.py:
    python forcher_eval.py

Outputs: data/results/rules/forcher/forcher_eval.{csv,txt}
"""

import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_tabular")
import run_level

DIR = f"{REPO_ROOT}/data/results/rules/forcher"
VARIANTS = ["strict_ge15", "strict_le15", "lenient_ge15", "lenient_le15"]


def f1(r):
    return 2 * r["precision"] * r["recall"] / max(r["precision"] + r["recall"], 1e-9)


def main():
    """Evaluates every variant overall (three IoU thresholds) and per match."""
    annotations = run_level.load_annotations()
    rows = []
    for variant in VARIANTS:
        runs = pd.read_csv(os.path.join(DIR, f"deep_runs_{variant}.csv"))
        for match, half in run_level.EXCLUDED_HALVES:
            runs = runs[~((runs.match_id == match) & (runs.half == half))]
        runs = runs.assign(score=1.0)
        for min_iou in (0.0, 0.3, 0.5):
            result = run_level.evaluate(runs, annotations, min_iou=min_iou)
            rows.append(
                dict(
                    variant=variant,
                    match="all",
                    min_iou=min_iou,
                    detections=len(runs),
                    events=result["events"],
                    found=result["found"],
                    precision=result["precision"],
                    recall=result["recall"],
                    f1=f1(result),
                    median_duration_s=runs.duration_s.median(),
                    median_peak_kmh=runs.peak_kmh.median(),
                )
            )
        for match, match_runs in runs.groupby("match_id"):
            result = run_level.evaluate(match_runs, annotations[annotations.match_id == match])
            rows.append(
                dict(
                    variant=variant,
                    match=match,
                    min_iou=0.0,
                    detections=len(match_runs),
                    events=result["events"],
                    found=result["found"],
                    precision=result["precision"],
                    recall=result["recall"],
                    f1=f1(result),
                )
            )
    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(DIR, "forcher_eval.csv"), index=False)
    text = table.to_string(index=False)
    print(text)
    with open(os.path.join(DIR, "forcher_eval.txt"), "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    main()
