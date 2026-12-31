"""Evaluation of the models without the pre-filter (scores from no_prefilter_score_tabpfn.py and
src_GNN/no_prefilter_score_gnn.py).

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python no_prefilter_eval.py
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, str(Path(__file__).parent))
_spec = importlib.util.spec_from_file_location("stage2", Path(__file__).with_name("xgboost_classifier.py"))
stage2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage2)
import run_level

sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import rules_lowestfn

with open(f"{REPO_ROOT}/src_pipeline/pipeline_config.json") as _file:
    KEEP_SHARE = json.load(_file)["keep_share"]["f1"]
BUDGETS = [1, 2, 4]
DIR = os.path.join(stage2.OUTPUT_DIR, "compare", "no_prefilter")


def first_failed_rule(full):
    """For every segment, the first rule of the pre-filter that removes it ("" for candidates)."""
    reason = pd.Series("", index=full.runId)
    df = full
    for name, rule in rules_lowestfn.RULES:
        kept = rule(df)
        reason[df.runId[~df.runId.isin(set(kept.runId))]] = name
        df = kept
    return reason


def main():
    """Evaluates every model and population at every budget and writes the results."""
    meta_cols = ["runId", "is_gt", "gt_ignore", "start_frame", "end_frame"] + run_level.KEY
    full = pd.read_csv(stage2.config.ALL_FEATURES_EVAL_FILE, low_memory=False)
    reason = first_failed_rule(full)
    meta = full[meta_cols].copy()
    meta["dropped_by"] = reason.reindex(meta.runId).to_numpy()
    annotations = run_level.load_annotations()
    tab = pd.read_csv(os.path.join(DIR, "tabpfn_all_segments.csv"))
    gnn = pd.read_csv(os.path.join(DIR, "gnn_graph_runs.csv"))
    n_cand = tab[tab.is_candidate].groupby("outer_match").size()
    budget = (n_cand * KEEP_SHARE).round().astype(int)

    # Populations with scores; the ensemble is the mean percentile rank within the ranked population of the match.
    graph_ids = set(gnn.runId)
    sets = {
        ("TabPFN", "candidates"): tab[tab.is_candidate],
        ("TabPFN", "graph runs"): tab[tab.runId.isin(graph_ids)],
        ("TabPFN", "all"): tab,
        ("GNN", "candidates"): gnn[gnn.is_candidate],
        ("GNN", "graph runs"): gnn,
    }
    for population in ("candidates", "graph runs"):
        t, g = sets[("TabPFN", population)], sets[("GNN", population)]
        both = t.merge(g[["runId", "proba"]], on="runId", suffixes=("_t", "_g"))
        both["proba"] = (
            both.groupby("outer_match").proba_t.rank(pct=True) + both.groupby("outer_match").proba_g.rank(pct=True)
        ) / 2
        sets[("Ensemble", population)] = both[["outer_match", "runId", "proba", "is_candidate"]]

    # Annotations that the pre-filter loses.
    cand_meta = meta[meta.runId.isin(set(tab.runId[tab.is_candidate]))].assign(score=1.0)
    _, found_by_rules = run_level.match_events(run_level.merge_events(cand_meta), annotations)
    lost = set(annotations.ann_id) - found_by_rules

    rows, lines = [], []
    for (model, population), scores in sets.items():
        d = scores.merge(meta, on="runId")
        counted = d.gt_ignore.fillna(0) != 1
        ap = average_precision_score(d.is_gt[counted], d.proba[counted])
        for b in BUDGETS:
            kept = pd.concat([g.nlargest(int(budget[m] * b), "proba") for m, g in d.groupby("outer_match")])
            kept_scored = kept.rename(columns={"proba": "score"})
            res = run_level.evaluate(kept_scored, annotations)
            _, found = run_level.match_events(run_level.merge_events(kept_scored), annotations)
            f1 = 2 * res["precision"] * res["recall"] / max(res["precision"] + res["recall"], 1e-9)
            drop = kept.dropped_by[kept.dropped_by != ""].value_counts()
            rows.append(
                dict(
                    model=model,
                    population=population,
                    n_ranked=len(d),
                    segment_ap=round(ap, 3),
                    budget=f"{b}x",
                    kept_segments=len(kept),
                    non_candidates_kept=int((~kept.is_candidate).sum()),
                    events=res["events"],
                    found=res["found"],
                    precision=round(res["precision"], 3),
                    recall=round(res["recall"], 3),
                    f1=round(f1, 3),
                    lost_runs_found=len(found & lost),
                    non_candidates_dropped_by=drop.to_dict(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(DIR, "results.csv"), index=False)
    lines += [
        f"Budget 1x = {int(budget.sum())} segments over the 4 held-out matches ({budget.to_dict()}); "
        f"annotations lost by the pre-filter: {len(lost)}",
        table.drop(columns="non_candidates_dropped_by").to_string(index=False),
        "",
        "Non-candidates among the kept segments, by the lowestFN rule that would have removed them:",
    ]
    for row in rows:
        if row["non_candidates_kept"]:
            lines.append(
                f"  {row['model']:8s} {row['population']:10s} {row['budget']}: {row['non_candidates_dropped_by']}"
            )
    # Rank of the annotated segments among all segments (TabPFN).
    d = tab.merge(meta, on="runId")
    d["rank_all"] = d.groupby("outer_match").proba.rank(ascending=False)
    gt = d[d.is_gt == 1]
    match_budget = gt.outer_match.map(budget)
    lines += [
        "",
        "TabPFN, GT segments (coverIoU) ranked among ALL segments of their match: "
        f"median rank {gt.rank_all.median():.0f}, in top 1x budget "
        f"{(gt.rank_all <= match_budget).mean():.0%}, in top 4x {(gt.rank_all <= 4 * match_budget).mean():.0%}; "
        f"GT segments outside the candidates: {int((~gt.is_candidate).sum())} of {len(gt)}",
    ]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(DIR, "results.txt"), "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    main()
