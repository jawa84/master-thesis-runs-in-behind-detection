"""Balanced accuracy (mean of sensitivity and specificity) of the final ensemble and of the rule sets.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python balanced_accuracy.py
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, str(Path(__file__).parent))
_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2, run_level = compare.stage2, compare.run_level

ENSEMBLES = {
    "ensemble": ["tabpfn", "gnn_all_pre_tuned"],  # final ensemble
    "all 8 models": [
        "xgboost",
        "tabpfn",
        "tabicl",
        "gnn",
        "gnn_all",
        "gnn_all_tab",
        "gnn_all_pre",
        "gnn_all_pre_tuned",
    ],
}
HIGHESTPREC = REPO_ROOT + "/data/results/rules/highestPrec/{m}/runs_behind_klemp_highestPrec.csv"


def metrics(y, pred):
    """Confusion counts and derived metrics of boolean labels and predictions."""
    tp, fn = int((pred & y).sum()), int((~pred & y).sum())
    tn, fp = int((~pred & ~y).sum()), int((pred & ~y).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return dict(
        TP=tp,
        FN=fn,
        TN=tn,
        FP=fp,
        sensitivity=sens,
        specificity=spec,
        balanced_accuracy=(sens + spec) / 2,
        precision=tp / max(tp + fp, 1),
        accuracy=(tp + tn) / (tp + tn + fp + fn),
    )


def main():
    """Computes the metrics of every operating point in both populations."""
    label_cols = [c for c in compare.LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        usecols=["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + label_cols,
        dtype={"gt_ann": str},
    )
    annotations = run_level.load_annotations()
    keys = ["outer_match", "split", "runId"]
    names = sorted({n for members in ENSEMBLES.values() for n in members})
    norm = {
        n: compare.percentile_scores(pd.read_csv(os.path.join(compare.OUTPUT_DIR, f"{n}_predictions.csv"))).set_index(
            keys
        )
        for n in names
    }
    # Kept held-out candidates per operating point; the thresholds come from the inner folds only.
    points = {}
    for label, members in ENSEMBLES.items():
        ens = norm[members[0]][["match_id", "is_gt"]].copy()
        ens["proba"] = np.mean([norm[n]["proba"].reindex(ens.index) for n in members], axis=0)
        ens = compare.with_labels(ens.reset_index(), meta)
        _, _, kept = compare.apply_inner_f1_thresholds(ens, meta, annotations)
        points[f"{label}, f1 (automatic)"] = set(pd.concat(kept.values()).runId)
        for target in (0.80, 0.90, 0.95):
            ids = []
            for _, fold in ens.groupby("outer_match"):
                t = stage2.threshold_for_recall_df(fold[fold.split == "inner"], target)
                test = fold[fold.split == "outer"]
                ids += list(test.runId[test.proba >= t])
            points[f"{label}, recall{int(target * 100)}"] = set(ids)
    candidates = set(meta.runId)
    points["rules lowestFN (all candidates)"] = candidates
    points["rules highestPrec (in-sample thresholds)"] = set(
        pd.read_csv(HIGHESTPREC.format(m=stage2.config.GT_MATCHING), usecols=["runId"]).runId
    )

    full = pd.read_csv(stage2.config.ALL_FEATURES_EVAL_FILE, usecols=["runId", "is_gt"] + label_cols, low_memory=False)
    full = full[np.asarray(stage2.label_mask(full))]
    cand = full[full.runId.isin(candidates)]
    rows = []
    for name, kept_ids in points.items():
        for population, df in (("ML stage: candidates", cand), ("whole pipeline: all segments", full)):
            if name.startswith("rules lowestFN") and population.startswith("ML"):
                continue  # every candidate is kept by definition
            m = metrics(df.is_gt.to_numpy() == 1, df.runId.isin(kept_ids).to_numpy())
            rows.append(dict(operating_point=name, population=population, segments=len(df), **m))
    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(compare.OUTPUT_DIR, "balanced_accuracy.csv"), index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
