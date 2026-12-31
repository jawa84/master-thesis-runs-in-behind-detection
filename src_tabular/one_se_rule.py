"""Standard error of the inner-fold run-level F1 of every model and ensemble, for the one-standard-error rule.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python one_se_rule.py
"""

import importlib.util
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2, run_level = compare.stage2, compare.run_level


def main():
    """Computes mean and standard error of the inner F1 for every candidate and marks those within one SE."""
    label_cols = [c for c in compare.LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        usecols=["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + label_cols,
        dtype={"gt_ann": str},
    )
    annotations = run_level.load_annotations()
    loaded = {
        n: pd.read_csv(os.path.join(compare.OUTPUT_DIR, f"{n}_predictions.csv"))
        for n in compare.MODELS
        if os.path.exists(os.path.join(compare.OUTPUT_DIR, f"{n}_predictions.csv"))
    }
    keys = ["outer_match", "split", "runId"]
    norm = {n: compare.percentile_scores(p).set_index(keys) for n, p in loaded.items()}
    candidates = {(n,): p for n, p in loaded.items()}
    for size in sorted({2, len(loaded)}):
        for combo in itertools.combinations(loaded, size):
            ens = norm[combo[0]][["match_id", "is_gt"]].copy()
            ens["proba"] = np.mean([norm[n]["proba"].reindex(ens.index) for n in combo], axis=0)
            candidates[combo] = ens.reset_index()
    rows = []
    for combo, predictions in candidates.items():
        metrics, folds, _ = compare.apply_inner_f1_thresholds(predictions, meta, annotations)
        values = np.array([folds[m] for m in sorted(folds)])
        rows.append(
            dict(
                candidate=" + ".join(combo),
                n_models=len(combo),
                **{f"inner_f1_{m}": folds[m] for m in sorted(folds)},
                inner_f1_mean=values.mean(),
                inner_f1_sd=values.std(ddof=1),
                inner_f1_se=values.std(ddof=1) / np.sqrt(len(values)),
                heldout_f1=metrics["f1"],
            )
        )
    table = pd.DataFrame(rows).sort_values("inner_f1_mean", ascending=False)
    best = table.iloc[0]
    bar = best.inner_f1_mean - best.inner_f1_se
    table["within_one_se"] = table.inner_f1_mean >= bar
    table.round(4).to_csv(os.path.join(compare.OUTPUT_DIR, "one_se_rule.csv"), index=False)
    print(f"best: {best.candidate} mean {best.inner_f1_mean:.4f}, SE {best.inner_f1_se:.4f} -> bar {bar:.4f}")
    print(table.drop(columns="heldout_f1").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
