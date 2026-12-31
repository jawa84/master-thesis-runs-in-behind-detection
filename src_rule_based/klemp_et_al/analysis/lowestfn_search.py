"""Run-level search for further cuts of the pre-filter (lowestFN), leave-one-match-out.

Usage (environment ``xgboost``):
    python lowestfn_search.py
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import highestprec_search
import rules_eval
import run_level

MIN_REMOVED = 10
MAX_STEPS = 10
OUT = f"{REPO_ROOT}/data/results/rules/analysis/lowestfn_search.json"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

highestprec_search.QS = np.r_[[0.01, 0.02, 0.03, 0.05, 0.07, 0.1], [0.9, 0.93, 0.95, 0.97, 0.98, 0.99]]
BASE = highestprec_search.BASE
D, R = highestprec_search.candidates(BASE)
POOL = D + R
LOOKUP = dict(POOL)


def evaluate(kept, ann):
    """Found annotations and number of events of the kept segments."""
    result = run_level.evaluate(kept.assign(score=1.0), ann)
    return result["tp"], result["events"]


def greedy(df, ann):
    """Greedy selection of cuts that lose no training annotation; returns (rule, events removed)."""
    mask = np.ones(len(df), dtype=bool)
    base_tp, events = evaluate(df, ann)
    chosen = []
    masks = {name: f(df).fillna(False).to_numpy() for name, f in POOL}
    for _ in range(MAX_STEPS):
        best = None
        for name, rule_mask in masks.items():
            if highestprec_search.criterion(name) in {highestprec_search.criterion(n) for n, _ in chosen}:
                continue
            candidate = mask & rule_mask
            if candidate.sum() == mask.sum() or candidate.sum() == 0:
                continue
            tp, n_events = evaluate(df[candidate], ann)
            if tp == base_tp and (best is None or n_events < best[1]):
                best = (name, n_events, candidate)
        if best is None or events - best[1] < MIN_REMOVED:
            break
        chosen.append((best[0], int(events - best[1])))
        events, mask = best[1], best[2]
    return chosen


def search_fold(match):
    """Search without one held-out match (None: on all matches)."""
    ann = run_level.load_annotations()
    if match is None:
        return None, greedy(BASE, ann)
    train = BASE[BASE.match_id != match].reset_index(drop=True)
    return match, greedy(train, ann[ann.match_id != match])


def apply(df, names):
    """Segments that pass all named rules."""
    mask = np.ones(len(df), dtype=bool)
    for n in names:
        mask &= LOOKUP[n](df).fillna(False).to_numpy()
    return df[mask]


if __name__ == "__main__":
    ann = run_level.load_annotations()
    matches = sorted(BASE.match_id.unique())
    with ProcessPoolExecutor(max_workers=len(matches) + 1) as pool:
        results = dict(pool.map(search_fold, matches + [None]))
    rows, held = [], []
    for match in matches:
        test = BASE[BASE.match_id == match].reset_index(drop=True)
        match_ann = ann[ann.match_id == match]
        kept = apply(test, [n for n, _ in results[match]])
        before, after = rules_eval.run_metrics(test, match_ann), rules_eval.run_metrics(kept, match_ann)
        held.append(kept)
        rows.append(
            dict(
                match=match,
                base_events=before["kept"],
                events=after["kept"],
                base_found=before["tp"],
                found=after["tp"],
                extra_lost=before["tp"] - after["tp"],
            )
        )
        print(f"--- held out {match}: {results[match]}")
    print(pd.DataFrame(rows).to_string(index=False))
    total = rules_eval.run_metrics(pd.concat(held), ann)
    base = rules_eval.run_metrics(BASE, ann)
    print(
        f"held-out pooled: events {base['kept']} -> {total['kept']}, found {base['tp']} -> {total['tp']} / "
        f"{total['gt']}, P {base['precision']:.3f} -> {total['precision']:.3f}"
    )
    print(f"\nfitted on all 4 matches: {results[None]}")
    full = rules_eval.run_metrics(apply(BASE, [n for n, _ in results[None]]), ann)
    print(f"in-sample: events {full['kept']}, found {full['tp']}, P {full['precision']:.3f}")
    with open(OUT, "w") as file:
        json.dump({"folds": {m: results[m] for m in matches}, "all": results[None], "heldout": rows}, file, indent=1)
