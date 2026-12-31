"""Held-out proposals for the four annotated matches, for inspection and plots.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU python heldout_proposals.py
"""

import importlib.util
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src_pipeline")
sys.path.insert(0, f"{ROOT}/src_tabular")
from step2_rules import OUT_DIR, to_events

_spec = importlib.util.spec_from_file_location("compare", f"{ROOT}/src_tabular/compare_models.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2, run_level = compare.stage2, compare.run_level

with open(f"{ROOT}/src_pipeline/pipeline_config.json") as _file:
    CONFIG = json.load(_file)


def main():
    """Writes the held-out proposals of every annotated match and prints the pooled result."""
    matching = stage2.config.GT_MATCHING
    if matching != CONFIG["matching"]:
        sys.exit(f"set RIB_GT_MATCHING={CONFIG['matching']} (pipeline_config.json), not {matching}")
    pred_dir = f"{ROOT}/data/results/xgBoost/final/stage2_{matching}/compare"
    keys = ["outer_match", "split", "runId"]
    scores = [
        compare.percentile_scores(pd.read_csv(os.path.join(pred_dir, f"{m}_predictions.csv"))).set_index(keys)
        for m in CONFIG["models"]
    ]
    ensemble = scores[0][["match_id", "is_gt"]].copy()
    ensemble["proba"] = sum(s["proba"].reindex(ensemble.index) for s in scores) / len(scores)
    ensemble = ensemble.reset_index()

    label_cols = [c for c in compare.LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        low_memory=False,
        dtype={"gt_ann": str},
        usecols=["runId", "is_gt", "start_frame", "end_frame", "team", "player", "position"]
        + run_level.KEY
        + label_cols,
    )
    annotations = run_level.load_annotations()
    metrics, inner_f1, kept = compare.apply_inner_f1_thresholds(
        ensemble, meta.drop(columns=["team", "player", "position"]), annotations
    )
    name = " + ".join(CONFIG["models"])
    for match, rows in kept.items():
        segments = (
            rows[["runId", "proba"]].rename(columns={"proba": "score"}).merge(meta.drop(columns="is_gt"), on="runId")
        )
        events = to_events(segments).sort_values("score", ascending=False)
        out = os.path.join(OUT_DIR, match, "rib_proposals_f1_heldout.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        events.to_csv(out, index=False)
        print(
            f"{match}: inner F1 {inner_f1[match]:.3f}, kept {len(rows)} held-out candidates -> "
            f"{len(events)} events -> {out}"
        )
    print(
        f"pooled held-out run level ({matching}, {name}): F1 {metrics['f1']:.4f} P {metrics['precision']:.4f} "
        f"R {metrics['recall']:.4f} ({metrics['events']} events, {metrics['found']} annotations found)"
    )


if __name__ == "__main__":
    main()
