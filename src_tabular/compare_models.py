"""Comparison of the models on the candidates of the pre-filter (XGBoost, TabPFN, TabICL, GNNs, ensembles).

Same candidates, features and threshold logic as xgboost_classifier.py. For every held-out match:
    inner: leave-one-match-out over the three training matches gives out-of-fold scores, which set the threshold
           per target recall (and, for XGBoost, the hyperparameters)
    outer: a model fitted on the three training matches scores the held-out match
Ensembles average the percentile of each model's score within its own inner scores. The GNN predictions come from
src_GNN/train.py.

Each model runs in its own environment; the report combines them:
    python compare_models.py predict xgboost      (environment ``xgboost``)
    python compare_models.py predict tabpfn 0     (environment ``tabpfn``, GPU 0)
    python compare_models.py predict tabicl 1     (environment ``tabicl``, GPU 1)
    python compare_models.py report               (environment ``xgboost``)

Outputs (<config.STAGE2_OUTPUT_DIR>/compare): <model>_predictions.csv, compare_results.txt,
f1_inner_threshold.csv, run_level_sensitivity.csv
"""

import importlib.util
import itertools
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# xgboost_classifier.py imports xgboost, which is not installed in the TabPFN and TabICL environments.
if importlib.util.find_spec("xgboost") is None:
    sys.modules["xgboost"] = types.SimpleNamespace(XGBClassifier=None)
_spec = importlib.util.spec_from_file_location("stage2", Path(__file__).with_name("xgboost_classifier.py"))
stage2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stage2)
import run_level

OUTPUT_DIR = os.path.join(stage2.OUTPUT_DIR, "compare")
MODELS = ["xgboost", "tabpfn", "tabicl", "gnn", "gnn_all", "gnn_all_tab", "gnn_all_pre", "gnn_all_pre_tuned"]


def encoded_features(df, features):
    """Categorical columns as integer codes (NaN if missing)."""
    X = df[features].copy()
    categorical = [i for i, col in enumerate(features) if col in stage2.CATEGORICAL_COLS]
    for col in stage2.CATEGORICAL_COLS:
        if col in X:
            X[col] = X[col].cat.codes.replace(-1, np.nan).astype(float)
    return X, categorical


def foundation_model(name, gpu, categorical):
    """TabPFN (v3.5) or TabICL classifier on one GPU."""
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V3_5, device=f"cuda:{gpu}", categorical_features_indices=categorical, random_state=42
        )
    from tabicl import TabICLClassifier

    return TabICLClassifier(device=f"cuda:{gpu}", random_state=42)


def foundation_fold(name, gpu, df, features, outer_match):
    """Inner and outer scores of TabPFN or TabICL for one held-out match."""
    X, categorical = encoded_features(df, features)
    y = df["is_gt"]
    valid = stage2.label_mask(df)  # ignored segments are not trained on
    train_mask = (df["match_id"] != outer_match).to_numpy()
    inner_proba = np.zeros(len(df))
    for inner_match in df.loc[train_mask, "match_id"].unique():
        test = (df["match_id"] == inner_match).to_numpy()
        fit = train_mask & ~test & valid
        model = foundation_model(name, gpu, categorical).fit(X[fit], y[fit])
        inner_proba[test] = model.predict_proba(X[test])[:, 1]
    model = foundation_model(name, gpu, categorical).fit(X[train_mask & valid], y[train_mask & valid])
    outer_proba = model.predict_proba(X[~train_mask])[:, 1]
    return inner_proba[train_mask], outer_proba, None


def xgboost_fold(gpu, df, features, outer_match):
    """Inner and outer scores of XGBoost with an inner grid search, and the chosen parameters."""
    train = df[df["match_id"] != outer_match]
    test = df[df["match_id"] == outer_match]
    valid = stage2.label_mask(train)
    y = train["is_gt"].to_numpy()[valid]
    groups = stage2.gt_groups(train[valid])
    best = None
    for params in stage2.PARAM_GRID:
        proba = stage2.leave_one_match_out_proba(train, features, params, gpu)
        threshold = stage2.threshold_for_recall(y, proba[valid], stage2.INNER_TARGET, groups)
        score = (stage2.precision_at(y, proba[valid], threshold), average_precision_score(y, proba[valid]))
        if best is None or score > best[0]:
            best = (score, params, proba)
    _, params, inner_proba = best
    fit = train[valid]
    model = stage2.make_model(params, fit["is_gt"], gpu)
    model.fit(fit[features], fit["is_gt"])
    return inner_proba, model.predict_proba(test[features])[:, 1], params


def predict_fold(name, gpu, outer_match):
    """Inner and outer predictions of one model for one held-out match."""
    df, features = stage2.load_candidates()
    started = time.time()
    if name == "xgboost":
        inner, outer, params = xgboost_fold(gpu, df, features, outer_match)
    else:
        inner, outer, params = foundation_fold(name, gpu, df, features, outer_match)
    train = df[df["match_id"] != outer_match]
    test = df[df["match_id"] == outer_match]
    print(f"[{name}] {outer_match} done in {time.time() - started:.0f}s {params or ''}", flush=True)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "outer_match": outer_match,
                    "split": "inner",
                    "runId": train["runId"].to_numpy(),
                    "match_id": train["match_id"].to_numpy(),
                    "is_gt": train["is_gt"].to_numpy(),
                    "proba": inner,
                }
            ),
            pd.DataFrame(
                {
                    "outer_match": outer_match,
                    "split": "outer",
                    "runId": test["runId"].to_numpy(),
                    "match_id": test["match_id"].to_numpy(),
                    "is_gt": test["is_gt"].to_numpy(),
                    "proba": outer,
                }
            ),
        ]
    )


def predict(name, gpu=None):
    """Predictions of one model for all held-out matches."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, features = stage2.load_candidates()
    matches = sorted(df["match_id"].unique())
    print(f"[{name}] {len(df)} candidates, {int(df.is_gt.sum())} GT, {len(features)} features", flush=True)
    if name == "xgboost":
        with ProcessPoolExecutor(max_workers=len(matches)) as pool:  # one process per fold, spread over the GPUs
            jobs = [
                pool.submit(predict_fold, name, stage2.GPUS[i % len(stage2.GPUS)], m) for i, m in enumerate(matches)
            ]
            folds = [job.result() for job in jobs]
    else:
        folds = [predict_fold(name, gpu, m) for m in matches]
    pd.concat(folds).to_csv(os.path.join(OUTPUT_DIR, f"{name}_predictions.csv"), index=False)


def percentile_scores(predictions):
    """Per outer fold: each score as its percentile among that fold's inner scores."""
    out = predictions.copy()
    for _, fold in predictions.groupby("outer_match"):
        reference = np.sort(fold.loc[fold.split == "inner", "proba"].to_numpy())
        out.loc[fold.index, "proba"] = np.searchsorted(reference, fold["proba"].to_numpy(), side="right") / len(
            reference
        )
    return out


SENSITIVITY_TARGETS = [0.95, 0.90, 0.80]
LABEL_COLS = ["gt_ignore", "gt_ann"]


def with_labels(predictions, meta):
    """Adds the label columns of the matching (if any) from the candidate file, by runId."""
    labels = [c for c in LABEL_COLS if c in meta]
    if not labels:
        return predictions
    return predictions.drop(columns=[c for c in labels if c in predictions]).merge(
        meta[["runId"] + labels], on="runId", how="left"
    )


def evaluate(predictions, gt_total, label, meta, annotations, sensitivity_rows):
    """Held-out recall and precision per target recall, with the thresholds from each fold's inner scores.

    Segment level: recall counts positive units (annotations for matchings with gt_ann), precision counts positive
    segments among the kept ones; ignored segments count in neither. Run level: the kept segments are merged into
    events and matched to the annotations (run_level.py).

    Returns:
        The report lines. Rows of the sensitivity analysis are appended to ``sensitivity_rows``.
    """
    predictions = with_labels(predictions, meta)
    outer = predictions[(predictions.split == "outer") & stage2.label_mask(predictions)]
    lines = [f"{label}: held-out average precision {average_precision_score(outer.is_gt, outer.proba):.3f}"]
    for target in stage2.TARGET_RECALLS:
        tp = kept = positive = 0  # tp: positive units (recall); positive: positive segments kept (precision)
        kept_ids = []
        for _, fold in predictions.groupby("outer_match"):
            threshold = stage2.threshold_for_recall_df(fold[fold.split == "inner"], target)
            test = fold[fold.split == "outer"]
            mask = (test.proba >= threshold).to_numpy()
            counted = stage2.label_mask(test)
            tp += stage2.gt_units(test[mask])
            kept += int((mask & counted).sum())
            positive += int(test.is_gt[mask & counted].sum())
            kept_ids.append(test.loc[mask, ["runId", "proba"]])  # ignored segments stay for the run level
        kept_segments = pd.concat(kept_ids).rename(columns={"proba": "score"}).merge(meta, on="runId")
        runs = run_level.evaluate(kept_segments, annotations)
        lines.append(
            f"  target {target:.2f}: segments kept={kept:5d} FN={gt_total - tp:3d} "
            f"recall={tp / gt_total:.3f} precision={positive / max(kept, 1):.3f}"
            f"  |  runs: {run_level.format_result(runs)}"
        )
        if target in SENSITIVITY_TARGETS:
            sensitivity_rows += run_level.sensitivity(kept_segments, annotations, f"{label} @ {target:.2f}")
    return lines


def rules_baseline(meta, annotations, gt_total, sensitivity_rows):
    """The pre-filter alone: every candidate is a detection."""
    kept_segments = meta.assign(score=1.0)
    tp = stage2.gt_units(meta)
    counted = int(stage2.label_mask(meta).sum())
    positive = int(meta.is_gt[stage2.label_mask(meta)].sum())
    runs = run_level.evaluate(kept_segments, annotations)
    sensitivity_rows += run_level.sensitivity(kept_segments, annotations, "rules only")
    return [
        f"rules only (all {len(meta)} candidates): segments FN={gt_total - tp:3d} recall={tp / gt_total:.3f} "
        f"precision={positive / counted:.3f}  |  runs: {run_level.format_result(runs)}"
    ]


F1_THRESHOLD_QUANTILES = np.linspace(0.5, 0.995, 100)  # candidate thresholds: quantiles of the inner scores


def run_f1(kept, meta, annotations):
    """Run-level F1 of the kept predictions and the full result (None if nothing is kept)."""
    if len(kept) == 0:
        return 0.0, None
    result = run_level.evaluate(
        kept[["runId", "proba"]].rename(columns={"proba": "score"}).merge(meta, on="runId"), annotations
    )
    p, r = result["precision"], result["recall"]
    return (2 * p * r / (p + r) if p + r else 0.0), result


def inner_f1_threshold(inner, meta, annotations):
    """Threshold with the best run-level F1 on a fold's inner (out-of-fold, training-match) scores."""
    ann = annotations[annotations.match_id.isin(inner.match_id.unique())]
    best = (-1.0, None)
    for t in np.unique(np.quantile(inner.proba, F1_THRESHOLD_QUANTILES)):
        f1, _ = run_f1(inner[inner.proba >= t], meta, ann)
        if f1 > best[0]:
            best = (f1, t)
    return best  # (inner F1, threshold)


def apply_inner_f1_thresholds(predictions, meta, annotations):
    """Per outer fold, the run-level F1-optimal threshold of the inner scores, applied to the held-out match.

    Returns:
        The pooled held-out metrics, the inner F1 per fold and the kept held-out rows per fold.
    """
    folds, kept = {}, {}
    for match, fold in predictions.groupby("outer_match"):
        inner_f1, t = inner_f1_threshold(fold[fold.split == "inner"], meta, annotations)
        test = fold[fold.split == "outer"]
        folds[match] = inner_f1
        kept[match] = test[test.proba >= t]
    f1, result = run_f1(pd.concat(kept.values()), meta, annotations)
    return (
        dict(
            f1=f1,
            precision=result["precision"],
            recall=result["recall"],
            events=result["events"],
            found=result["found"],
        ),
        folds,
        kept,
    )


def f1_summary(candidates, meta, annotations):
    """Run-level F1 with inner-fold thresholds for every model and ensemble, and the model choice by inner folds.

    For the model choice, the model with the best inner F1 is taken per outer fold.

    Returns:
        The table, the chosen model per fold, and the model with the best pooled held-out F1.
    """
    rows, inner, kept = [], {}, {}
    for name, predictions in candidates.items():
        metrics, inner[name], kept[name] = apply_inner_f1_thresholds(predictions, meta, annotations)
        rows.append(dict(model=name, **metrics, inner_f1_mean=float(np.mean(list(inner[name].values())))))
    matches = sorted(next(iter(inner.values())))
    chosen = {m: max(candidates, key=lambda n: inner[n][m]) for m in matches}
    f1, result = run_f1(pd.concat([kept[chosen[m]][m] for m in matches]), meta, annotations)
    rows.append(
        dict(
            model="SELECTED BY INNER FOLDS (" + ", ".join(f"{m}: {chosen[m]}" for m in matches) + ")",
            f1=f1,
            precision=result["precision"],
            recall=result["recall"],
            events=result["events"],
            found=result["found"],
            inner_f1_mean=np.nan,
        )
    )
    table = pd.DataFrame(rows)
    final = table.iloc[:-1].sort_values("f1", ascending=False).iloc[0]["model"]
    return table, chosen, final


def report():
    """Evaluates all saved predictions and ensembles and writes the comparison."""
    gt_total = int(stage2.gt_units_per_match().sum())
    label_cols = [c for c in LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        usecols=["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + label_cols,
        dtype={"gt_ann": str},
    )
    annotations = run_level.load_annotations()
    sensitivity_rows = []
    loaded = {
        name: pd.read_csv(os.path.join(OUTPUT_DIR, f"{name}_predictions.csv"))
        for name in MODELS
        if os.path.exists(os.path.join(OUTPUT_DIR, f"{name}_predictions.csv"))
    }
    outer_gt = stage2.gt_units(meta)
    gt_unit = "annotations" if "gt_ann" in meta else "GT segments"
    n_ignored = len(meta) - int(stage2.label_mask(meta).sum())
    ignored = f", {n_ignored} ignored (other fragments of annotated runs)" if label_cols else ""
    lines = [
        f"GT matching: {stage2.config.GT_MATCHING}. Segment-level GT counted as {gt_unit}{ignored}.",
        f"Candidates: {len(meta)} runs, {outer_gt} of {gt_total} GT "
        f"(FN below includes the {gt_total - outer_gt} GT lost by the rules)",
        f"Run level: kept segments of one player that are direct neighbours or have a dropped part of at most "
        f"{run_level.MAX_DROPPED_S} s between them are merged into one event (no labels); "
        f"events matched one-to-one to {len(annotations)} annotations, any overlap. "
        f"Other gaps / IoU >= 0.3, 0.5 in run_level_sensitivity.csv",
        "",
    ]
    lines += rules_baseline(meta, annotations, gt_total, sensitivity_rows) + [""]
    for name, predictions in loaded.items():
        lines += evaluate(predictions, gt_total, name, meta, annotations, sensitivity_rows) + [""]

    keys = ["outer_match", "split", "runId"]
    normalised = {name: percentile_scores(p).set_index(keys) for name, p in loaded.items()}
    # Ensembles of every pair and of all models.
    candidates = dict(loaded)
    for size in sorted({2, len(loaded)}):
        for combo in itertools.combinations(loaded, size):
            ensemble = normalised[combo[0]][["match_id", "is_gt"]].copy()
            ensemble["proba"] = np.mean([normalised[name]["proba"].reindex(ensemble.index) for name in combo], axis=0)
            candidates["ensemble " + " + ".join(combo)] = ensemble.reset_index()
            lines += evaluate(
                ensemble.reset_index(), gt_total, "ensemble " + " + ".join(combo), meta, annotations, sensitivity_rows
            ) + [""]

    table, chosen, final = f1_summary(candidates, meta, annotations)
    table.round(4).to_csv(os.path.join(OUTPUT_DIR, "f1_inner_threshold.csv"), index=False)
    lines += [
        "Run level, F1-optimal threshold chosen on the inner folds (fully automatic path):",
        table.sort_values("f1", ascending=False).round(3).to_string(index=False),
        "",
        f"Model chosen by the inner folds per held-out match: {chosen}",
        f"Final model for the pipeline (best pooled held-out F1 = cross-validation over all labelled matches): {final}",
        "",
    ]

    pd.DataFrame(sensitivity_rows).to_csv(os.path.join(OUTPUT_DIR, "run_level_sensitivity.csv"), index=False)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUTPUT_DIR, "compare_results.txt"), "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        report()
