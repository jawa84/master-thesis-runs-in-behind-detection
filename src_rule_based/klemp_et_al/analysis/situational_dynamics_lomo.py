"""Leave-one-match-out check of the candidate rules of situational_dynamics.py (part 3) on top of highestPrec.

Usage (environment ``xgboost``):
    python situational_dynamics_lomo.py [training recall floor, default 0.84]
"""

import os
import sys
import warnings

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
from situational_dynamics import CANDIDATES, ann, conditions, df, hp, rules_eval  # runs situational_dynamics

warnings.filterwarnings("ignore")

TRAIN_FLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.84
full = np.logical_and.reduce(list(conditions(df, hp, True).values()))
masks = {k: full & np.nan_to_num(f(), nan=False).astype(bool) for k, f in CANDIDATES.items()}
FAMILIES = {
    "speed if far": [k for k in masks if k.startswith("speed")],
    "run length if far": [k for k in masks if k.startswith("run length")],
    "all candidates": [k for k in masks if k != "none (current)"],
}
matches = sorted(df.match_id.unique())


def metrics(mask, match_set):
    sel = df.match_id.isin(match_set).to_numpy()
    return rules_eval.run_metrics(df[mask & sel], ann[ann.match_id.isin(match_set)].reset_index(drop=True))


print(f"\n== LOMO, training recall floor {TRAIN_FLOOR}")
for family, keys in FAMILIES.items():
    total = dict(tp=0, fp=0, gt=0)
    base = dict(tp=0, fp=0, gt=0)
    for held in matches:
        train = [m for m in matches if m != held]
        best, best_f1 = "none (current)", metrics(masks["none (current)"], train)["f1"]
        for k in keys:
            train_metrics = metrics(masks[k], train)
            if train_metrics["recall"] >= TRAIN_FLOOR and train_metrics["f1"] > best_f1:
                best, best_f1 = k, train_metrics["f1"]
        held_out = metrics(masks[best], [held])
        current = metrics(masks["none (current)"], [held])
        for counts, result in ((total, held_out), (base, current)):
            for c in counts:
                counts[c] += result[c]
        print(
            f"{family:18s} held {held}: chosen '{best}' -> F1 {held_out['f1']:.3f} (current {current['f1']:.3f}), "
            f"R {held_out['recall']:.3f} (current {current['recall']:.3f})"
        )
    for name, counts in (("with extra rule", total), ("current", base)):
        precision = counts["tp"] / (counts["tp"] + counts["fp"])
        recall = counts["tp"] / counts["gt"]
        f1 = 2 * precision * recall / (precision + recall)
        print(f"   pooled {name:16s}: TP {counts['tp']} FP {counts['fp']} P {precision:.3f} R {recall:.3f} F1 {f1:.3f}")
