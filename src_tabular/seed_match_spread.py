"""Spread of the held-out results over the matches and over the random seeds.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python seed_match_spread.py
"""

import importlib.util
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2, run_level = compare.stage2, compare.run_level

GNN, TAB = "gnn_all_pre_tuned", "tabpfn"
GNN_SEEDS, TAB_SEEDS = [0, 1, 2], [42, 0, 1]
KEYS = ["outer_match", "split", "runId"]
ALL_MODELS = ["xgboost", "tabpfn", "tabicl", "gnn", "gnn_all", "gnn_all_tab", "gnn_all_pre", GNN]


def ensemble(*predictions):
    """Mean percentile score of the given predictions."""
    normalised = [compare.percentile_scores(p).set_index(KEYS) for p in predictions]
    out = normalised[0][["match_id", "is_gt"]].copy()
    out["proba"] = np.mean([n["proba"].reindex(out.index) for n in normalised], axis=0)
    return out.reset_index()


def scores(predictions, meta, annotations):
    """Pooled and per-match held-out metrics with the inner-fold F1 threshold."""
    pooled, _, kept = compare.apply_inner_f1_thresholds(predictions, meta, annotations)
    labelled = compare.with_labels(predictions, meta)
    outer = labelled[(labelled.split == "outer") & stage2.label_mask(labelled)]
    rows = [
        dict(
            match="pooled",
            f1=pooled["f1"],
            precision=pooled["precision"],
            recall=pooled["recall"],
            events=pooled["events"],
            ap=average_precision_score(outer.is_gt, outer.proba),
        )
    ]
    for match in sorted(kept):
        f1, result = compare.run_f1(kept[match], meta, annotations[annotations.match_id == match])
        o = outer[outer.outer_match == match]
        rows.append(
            dict(
                match=match,
                f1=f1,
                precision=result["precision"] if result else 0.0,
                recall=result["recall"] if result else 0.0,
                events=result["events"] if result else 0,
                ap=average_precision_score(o.is_gt, o.proba),
            )
        )
    return rows


def load(path):
    return pd.read_csv(os.path.join(compare.OUTPUT_DIR, path))


def main():
    """Computes both views and writes the tables and the summary."""
    out_dir = os.path.join(compare.OUTPUT_DIR, "spread")
    os.makedirs(out_dir, exist_ok=True)
    label_cols = [c for c in compare.LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        usecols=["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + label_cols,
        dtype={"gt_ann": str},
    )
    annotations = run_level.load_annotations()

    # 1. Per match, for the evaluated configurations.
    evaluated = {name: load(f"{name}_predictions.csv") for name in ALL_MODELS}
    evaluated[f"ensemble {TAB} + {GNN} (FINAL)"] = ensemble(evaluated[TAB], evaluated[GNN])
    evaluated["ensemble all 8 models"] = ensemble(*[evaluated[name] for name in ALL_MODELS])
    per_match = pd.DataFrame(
        [dict(model=name, **row) for name, p in evaluated.items() for row in scores(p, meta, annotations)]
    )
    per_match.round(4).to_csv(os.path.join(out_dir, "per_match.csv"), index=False)

    # 2. Per seed.
    gnn = {s: load(f"seeds/{GNN}_seed{s}_predictions.csv") for s in GNN_SEEDS}
    tab = {s: load(f"seeds/{TAB}_seed{s}_predictions.csv") for s in TAB_SEEDS}
    runs = {}
    for s in GNN_SEEDS:
        runs[("gnn single seed", f"gnn{s}")] = gnn[s]
    runs[("gnn 3-seed mean (evaluated)", "gnn0-2")] = evaluated[GNN]
    for t in TAB_SEEDS:
        runs[("tabpfn single seed", f"tab{t}")] = tab[t]
    for t, s in itertools.product(TAB_SEEDS, GNN_SEEDS):
        runs[("ensemble tabpfn + gnn single seed", f"tab{t}+gnn{s}")] = ensemble(tab[t], gnn[s])
    for t in TAB_SEEDS:
        runs[("ensemble tabpfn + gnn 3-seed mean (FINAL config)", f"tab{t}+gnn0-2")] = ensemble(tab[t], evaluated[GNN])
    per_seed = pd.DataFrame(
        [
            dict(group=group, seeds=seeds, **row)
            for (group, seeds), p in runs.items()
            for row in scores(p, meta, annotations)
        ]
    )
    per_seed.round(4).to_csv(os.path.join(out_dir, "per_seed.csv"), index=False)

    lines = ["Per match (held-out, inner-fold F1 threshold, run level; AP = segment level):"]
    for metric in ["f1", "ap"]:
        table = per_match.pivot(index="model", columns="match", values=metric)
        matches = [c for c in table.columns if c != "pooled"]
        table["mean"], table["sd"] = table[matches].mean(axis=1), table[matches].std(axis=1, ddof=1)
        table["min"], table["max"] = table[matches].min(axis=1), table[matches].max(axis=1)
        lines += [f"\n{metric.upper()}", table.round(3).to_string()]
    lines.append("\nPer seed (pooled held-out):")
    pooled = per_seed[per_seed.match == "pooled"]
    lines.append(
        pooled[["group", "seeds", "f1", "precision", "recall", "events", "ap"]].round(3).to_string(index=False)
    )
    summary = pooled.groupby("group", sort=False).agg(
        n=("f1", "size"),
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
        f1_min=("f1", "min"),
        f1_max=("f1", "max"),
        ap_mean=("ap", "mean"),
        ap_sd=("ap", "std"),
    )
    lines += ["\nPer seed, summary (pooled held-out F1 / AP over the seed runs):", summary.round(3).to_string()]
    by_match = (
        per_seed[per_seed.match != "pooled"]
        .groupby(["group", "match"], sort=False)["f1"]
        .agg(["mean", "std", "min", "max"])
    )
    lines += [
        "\nPer seed and match (F1 spread over the seed runs within one held-out match):",
        by_match.round(3).to_string(),
    ]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    main()
