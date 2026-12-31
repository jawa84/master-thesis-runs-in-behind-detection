"""XGBoost on the candidates of the pre-filter (lowestFN), evaluated leave-one-match-out.

The evaluation is nested, so no threshold or hyperparameter sees the match it is scored on:
    outer: hold out one match
    inner: leave-one-match-out over the remaining matches to choose the hyperparameters (best precision at
           INNER_TARGET recall) and one probability threshold per target recall
The outer folds and a final model on all matches run in parallel on the GPUs.

The other model scripts import the label helpers (label_mask, gt_units, threshold_for_recall, ...) and DROP_COLS.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU python xgboost_classifier.py

Outputs (config.STAGE2_OUTPUT_DIR): stage2_heldout_predictions.csv, stage2_results.txt, the final model and its
configuration and feature gains.
"""

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{PROJECT_ROOT}/src_features/features")
import config

CANDIDATES_FILE = config.CANDIDATES_FILE
ALL_RUNS_FILE = config.ALL_FEATURES_EVAL_FILE
OUTPUT_DIR = config.STAGE2_OUTPUT_DIR

GPUS = [0, 1]
TARGET_RECALLS = [0.99, 0.98, 0.97, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50]
INNER_TARGET = 0.9  # hyperparameters are chosen for precision at this recall

# Identifiers, raw coordinates, the possessing team, columns that are constant within the candidates, and the labels.
DROP_COLS = [
    "runId",
    "match_id",
    "half",
    "team_ha",
    "team",
    "player",
    "jID",
    "xID",
    "start_frame",
    "end_frame",
    "start_timecode",
    "end_timecode",
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "attack_sign",
    "possession_team_start",
    "power_distance_ratio",
    "ball_alive_start",
    "poss_any_run",  # fixed by the rules of the pre-filter
    "is_gt",
    "gt_ignore",
    "gt_ann",
]
CATEGORICAL_COLS = [
    "zone_start",
    "third_start",
    "lane_start",
    "zone_end",
    "third_end",
    "lane_end",
    "speed_category",
    "run_shape",
    "position",
]

PARAM_KEYS = ("max_depth", "learning_rate", "n_estimators", "min_child_weight", "scale_pos_weight")
PARAM_GRID = [
    dict(zip(PARAM_KEYS, combo))
    for combo in itertools.product([2, 3, 4, 6], [0.03, 0.1], [200, 400, 800], [1, 5], ["1", "sqrt", "ratio"])
]


def load_candidates():
    """Candidates of the pre-filter with categorical and boolean columns converted, and the feature columns."""
    df = pd.read_csv(CANDIDATES_FILE, low_memory=False)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype("category")  # same categories in every fold
    features = [col for col in df.columns if col not in DROP_COLS]
    for col in features:
        if df[col].dtype == bool or df[col].dtype == object:
            df[col] = df[col].astype(float)
    return df, features


def make_model(params, y_train, gpu):
    """XGBoost classifier for one parameter set; scale_pos_weight "1", "sqrt" or "ratio" of negatives/positives."""
    ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    weight = {"1": 1.0, "sqrt": np.sqrt(ratio), "ratio": ratio}[params["scale_pos_weight"]]
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        device=f"cuda:{gpu}",
        enable_categorical=True,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        n_estimators=params["n_estimators"],
        min_child_weight=params["min_child_weight"],
        scale_pos_weight=weight,
    )


def threshold_for_recall(y, proba, target, groups=None):
    """Highest threshold whose recall on (y, proba) is still at least target.

    Args:
        y: Labels.
        proba: Scores.
        target: Target recall.
        groups: Annotation of each row, or None. With groups, recall counts annotations, and an annotation is kept
            if any of its positive segments is kept. Without, every positive row counts on its own.

    Returns:
        The threshold.
    """
    gt_scores = proba[y == 1]
    if groups is not None:
        gt_scores = pd.Series(gt_scores).groupby(np.asarray(groups)[y == 1]).max().to_numpy()
    gt_scores = np.sort(gt_scores)[::-1]
    needed = int(np.ceil(target * len(gt_scores)))
    return gt_scores[needed - 1]


def precision_at(y, proba, threshold):
    kept = proba >= threshold
    return y[kept].sum() / max(kept.sum(), 1)


# argmaxIoU and coverIoU: rows with gt_ignore = 1 are left out of training, thresholds and segment counts, but still
# predicted; positives are counted per annotation (gt_ann). overlap counts every positive segment on its own.


def label_mask(df):
    """True for rows that count (not ignored)."""
    if "gt_ignore" in df:
        return (df["gt_ignore"].fillna(0) == 0).to_numpy()
    return np.ones(len(df), dtype=bool)


def gt_groups(df):
    """Annotation per row for threshold_for_recall, or None (one unit per positive row)."""
    return df["gt_ann"].fillna("").to_numpy() if "gt_ann" in df else None


def gt_units(df):
    """Number of GT units in df: annotations if gt_ann exists, else positive rows."""
    positive = df[(df["is_gt"] == 1) & label_mask(df)]
    return int(positive["gt_ann"].nunique()) if "gt_ann" in df else int(len(positive))


def threshold_for_recall_df(df, target, score="proba"):
    """threshold_for_recall on a DataFrame with is_gt, score and optional label columns."""
    df = df[label_mask(df)]
    return threshold_for_recall(df["is_gt"].to_numpy(), df[score].to_numpy(), target, gt_groups(df))


def leave_one_match_out_proba(df, features, params, gpu):
    """Scores of every row from a model trained on the other matches."""
    proba = np.zeros(len(df))
    valid = label_mask(df)
    for match in df["match_id"].unique():
        test = (df["match_id"] == match).to_numpy()
        fit = ~test & valid
        model = make_model(params, df.loc[fit, "is_gt"], gpu)
        model.fit(df.loc[fit, features], df.loc[fit, "is_gt"])
        proba[test] = model.predict_proba(df.loc[test, features])[:, 1]
    return proba


def select_and_fit(train, features, gpu, label):
    """Inner leave-one-match-out grid search.

    Args:
        train: Training candidates.
        features: Feature columns.
        gpu: GPU index.
        label: Name of the fold for the progress output.

    Returns:
        The best parameters, one threshold per target recall, and the model fitted on all of ``train``.
    """
    valid = label_mask(train)
    y = train["is_gt"].to_numpy()[valid]
    groups = gt_groups(train[valid])
    best = None
    started = time.time()
    for i, params in enumerate(PARAM_GRID):
        proba = leave_one_match_out_proba(train, features, params, gpu)[valid]
        threshold = threshold_for_recall(y, proba, INNER_TARGET, groups)
        score = (precision_at(y, proba, threshold), average_precision_score(y, proba))
        if best is None or score > best[0]:
            best = (score, params, proba)
        if (i + 1) % 24 == 0:
            print(
                f"[{label}] {i + 1}/{len(PARAM_GRID)} params, best so far {best[1]} "
                f"precision@{INNER_TARGET}={best[0][0]:.3f}, {time.time() - started:.0f}s",
                flush=True,
            )
    (_, params, proba) = best
    thresholds = {target: float(threshold_for_recall(y, proba, target, groups)) for target in TARGET_RECALLS}
    fit = train[valid]
    model = make_model(params, fit["is_gt"], gpu)
    model.fit(fit[features], fit["is_gt"])
    return params, thresholds, model


def outer_fold(match, gpu):
    """Selects and trains on the other matches and predicts the held-out match."""
    df, features = load_candidates()
    train, test = df[df["match_id"] != match], df[df["match_id"] == match]
    params, thresholds, model = select_and_fit(train, features, gpu, f"outer {match}")
    proba = model.predict_proba(test[features])[:, 1]
    predictions = pd.DataFrame(
        {"runId": test["runId"].to_numpy(), "match_id": match, "is_gt": test["is_gt"].to_numpy(), "proba": proba}
    )
    for col in ("gt_ignore", "gt_ann"):
        if col in test:
            predictions[col] = test[col].to_numpy()
    return dict(match=match, params=params, thresholds=thresholds, predictions=predictions)


def final_model(gpu):
    """Selects and trains on all matches and saves the model and its feature gains."""
    df, features = load_candidates()
    params, thresholds, model = select_and_fit(df, features, gpu, "final, all matches")
    model.save_model(os.path.join(OUTPUT_DIR, "stage2_final_model.json"))
    importance = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    importance.to_csv(os.path.join(OUTPUT_DIR, "stage2_final_feature_gain.csv"), header=["gain"])
    return dict(params=params, thresholds=thresholds, top_features=importance.head(25).round(2).to_dict())


def gt_units_per_match():
    """Positive units (annotations with gt_ann, else positive segments) per match among all segments."""
    columns = pd.read_csv(ALL_RUNS_FILE, nrows=0).columns
    usecols = ["match_id", "is_gt"] + [c for c in ("gt_ignore", "gt_ann") if c in columns]
    runs = pd.read_csv(ALL_RUNS_FILE, usecols=usecols, dtype={"gt_ann": str})
    return pd.Series({match: gt_units(group) for match, group in runs.groupby("match_id")})


def report(folds, final, gt_per_match):
    """Writes the held-out predictions, the results per target recall and the final configuration."""
    predictions = pd.concat([fold["predictions"] for fold in folds], ignore_index=True)
    predictions.to_csv(os.path.join(OUTPUT_DIR, "stage2_heldout_predictions.csv"), index=False)
    gt_total = int(gt_per_match.sum())
    valid = predictions[label_mask(predictions)]
    lines = [
        f"Stage 1 candidates: {len(predictions)} runs ({len(valid)} not ignored), "
        f"{gt_units(predictions)} of {gt_total} GT",
        f"Held-out average precision (stage 2 only): {average_precision_score(valid.is_gt, valid.proba):.3f}",
        "",
    ]
    for target in TARGET_RECALLS:
        tp = kept = positive = 0
        per_match = []
        for fold in folds:
            p = fold["predictions"]
            p = p[label_mask(p)]
            mask = p.proba >= fold["thresholds"][target]
            fold_tp = gt_units(p[mask])
            tp += fold_tp
            kept += int(mask.sum())
            positive += int(p.is_gt[mask].sum())
            per_match.append(f"{fold['match']}:{fold_tp}/{int(gt_per_match[fold['match']])}")
        lines.append(
            f"target {target:.2f}: kept={kept:5d} TP={tp} FN={gt_total - tp} "
            f"recall={tp / gt_total:.3f} precision={positive / max(kept, 1):.3f}  [{', '.join(per_match)}]"
        )
    lines += ["", "Chosen per outer fold:"] + [f"  {f['match']}: {f['params']}" for f in folds]
    lines += [
        "",
        f"Final model (all matches): {final['params']}",
        f"Thresholds: {final['thresholds']}",
        f"Top features by gain: {json.dumps(final['top_features'], indent=1)}",
    ]
    text = "\n".join(lines)
    print(text, flush=True)
    with open(os.path.join(OUTPUT_DIR, "stage2_results.txt"), "w") as file:
        file.write(text + "\n")
    with open(os.path.join(OUTPUT_DIR, "stage2_final_model_config.json"), "w") as file:
        json.dump(dict(params=final["params"], thresholds=final["thresholds"]), file, indent=1)


def main():
    """Runs the outer folds and the final model in parallel and writes the report."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df, features = load_candidates()
    gt_per_match = gt_units_per_match()
    print(
        f"{len(df)} candidates, {gt_units(df)} GT, {len(features)} features, {len(PARAM_GRID)} parameter sets",
        flush=True,
    )

    matches = sorted(df["match_id"].unique())
    # The worker processes must not inherit a CUDA context, so every job loads its own data.
    with ProcessPoolExecutor(max_workers=len(matches) + 1) as pool:
        fold_jobs = [pool.submit(outer_fold, match, GPUS[i % len(GPUS)]) for i, match in enumerate(matches)]
        final_job = pool.submit(final_model, GPUS[len(matches) % len(GPUS)])
        folds = [job.result() for job in fold_jobs]
        final = final_job.result()
    report(folds, final, gt_per_match)


if __name__ == "__main__":
    main()
