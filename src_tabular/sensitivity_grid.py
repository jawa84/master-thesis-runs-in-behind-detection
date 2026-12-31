"""Sensitivity of the run-level results to the evaluation settings.

Usage (environment ``xgboost``), after ``highestprec_search.py 0.84``:
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python sensitivity_grid.py
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rb", HERE / "random_baselines.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)
compare, stage2, run_level, rules_eval = rb.compare, rb.stage2, rb.run_level, rb.rules_eval
highestprec_search = rb.highestprec_search

OUT = rb.OUT_DIR / "sensitivity_grid.csv"
MODELS = {
    "XGBoost": ["xgboost"],
    "TabPFN": ["tabpfn"],
    "Pretrained GNN": ["gnn_all_pre_tuned"],
    "Final ensemble": rb.FINAL_MODELS,
}
EXPECTED_MAIN_F1 = {
    "Pre-filter rules": 0.318,
    "Standalone rules (held-out)": 0.459,
    "XGBoost": 0.574,
    "TabPFN": 0.605,
    "Pretrained GNN": 0.617,
    "Final ensemble": 0.658,
}


def model_kept(names, meta, ann):
    """Held-out kept runIds at the inner-fold F1 threshold.

    A single model uses its raw scores, an ensemble the mean of the percentiles within
    each model.
    """
    keys = ["outer_match", "split", "runId"]
    raw = {n: pd.read_csv(Path(compare.OUTPUT_DIR) / f"{n}_predictions.csv") for n in names}
    norm = {n: (compare.percentile_scores(p) if len(names) > 1 else p).set_index(keys) for n, p in raw.items()}
    scores = norm[names[0]][["match_id", "is_gt"]].copy()
    scores["proba"] = np.mean([norm[n]["proba"].reindex(scores.index) for n in names], axis=0)
    scores = compare.with_labels(scores.reset_index(), meta)
    _, _, kept = compare.apply_inner_f1_thresholds(scores, meta, ann)
    return set(pd.concat(kept.values()).runId)


def main():
    """Evaluates every method in every setting and checks the main setting."""
    ann = run_level.load_annotations()
    seg = rules_eval.load_runs("coverIoU")[rb.SEG_COLS].reset_index(drop=True)
    matches = sorted(seg.match_id.unique())
    meta_cols = ["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + ["gt_ignore", "gt_ann"]
    meta = pd.read_csv(stage2.CANDIDATES_FILE, usecols=meta_cols, dtype={"gt_ann": str})

    methods = {"Pre-filter rules": set(meta.runId)}
    with open(rb.HP_HELDOUT_JSON) as file:
        folds = json.load(file)["folds"]
    held = set()
    base = highestprec_search.BASE
    for m in matches:
        test = base[base.match_id == m].reset_index(drop=True)
        names = [n for n, _ in folds[m]["definition"]] + [n for n, _ in folds[m]["rib"]]
        held |= set(test[highestprec_search.apply(test, names)].runId)
    methods["Standalone rules (held-out)"] = held
    for label, names in MODELS.items():
        methods[label] = model_kept(names, meta, ann)

    rows = []
    for label, ids in methods.items():
        kept = seg[seg.runId.isin(ids)]
        for gap in run_level.SENSITIVITY_GAPS:
            for min_iou in run_level.SENSITIVITY_MIN_IOU:
                r = rb.metrics(kept, ann, min_iou, gap=gap)
                rows.append(dict(method=label, gap_frames="none" if gap is None else gap, min_iou=min_iou, **r))
    t = pd.DataFrame(rows)
    main_rows = t[(t.gap_frames == run_level.GAP_FRAMES) & (t.min_iou == 0.0)].set_index("method").f1
    for label, f1 in EXPECTED_MAIN_F1.items():
        assert abs(main_rows[label] - f1) < 0.0006, (label, main_rows[label], f1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    print(t.pivot_table(index=["method", "gap_frames"], columns="min_iou", values="f1", sort=False).round(3))
    print("main setting reproduces the main F1 of every method; written", OUT)


if __name__ == "__main__":
    main()
