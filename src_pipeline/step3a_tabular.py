"""Pipeline step 3a: scores the candidates of a new match with a tabular model trained on all annotated matches.

Training data: the candidates of the four annotated matches with the labels of RIB_GT_MATCHING (set by
run_pipeline.sh from pipeline_config.json). Same features, coding and settings as the evaluation.

XGBoost chooses its hyperparameters leave-one-match-out over the four matches; the model is cached in
data/results/pipeline/models/<matching>/. The fitted state of TabPFN (preprocessed training candidates and labels,
not the weights) is saved on the first run in the same folder (tabpfn.tabpfn_fit, tabpfn_inputs.json); later runs
load it. Delete both files to refit after a change of features, rules or labels. TabICL is not cached. The labels
of the new match are not read.

Usage:
    python step3a_tabular.py xgboost <match_id>   (environment ``xgboost``)
    python step3a_tabular.py tabpfn <match_id>    (environment ``tabpfn``)
    python step3a_tabular.py tabicl <match_id>    (environment ``tabicl``; HF_HUB_OFFLINE=1, HF_HUB_CACHE set)

Output: data/results/pipeline/<match_id>/scores_<model>.csv (runId, proba)
"""

import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XGB_DIR = Path(f"{ROOT}/src_tabular")
sys.path.insert(0, str(XGB_DIR))
if importlib.util.find_spec("xgboost") is None:
    # xgboost_classifier.py imports xgboost, which is not installed in the TabPFN and TabICL environments.
    _stub = types.ModuleType("xgboost")
    _stub.XGBClassifier = None
    _stub.__spec__ = importlib.machinery.ModuleSpec("xgboost", None)
    sys.modules["xgboost"] = _stub
_spec = importlib.util.spec_from_file_location("compare", XGB_DIR / "compare_models.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2 = compare.stage2

OUT_DIR = f"{ROOT}/data/results/pipeline"
GPU = int(os.environ.get("PIPELINE_GPU", "0"))


def load_new(match_id, features, categories):
    """Candidates of the new match with the features, categories and types of the training table."""
    new = pd.read_csv(os.path.join(OUT_DIR, match_id, "candidates.csv"), low_memory=False)
    for col in stage2.CATEGORICAL_COLS:
        new[col] = pd.Categorical(new[col], categories=categories[col])
    for col in features:
        if col not in new:
            new[col] = np.nan
        elif col not in stage2.CATEGORICAL_COLS and (new[col].dtype == bool or new[col].dtype == object):
            new[col] = new[col].astype(float)
    return new


def xgboost_model(train, features, matching):
    """Loads the cached XGBoost model, or selects, fits and caches it."""
    import xgboost

    model_dir = os.path.join(OUT_DIR, "models", matching)
    path = os.path.join(model_dir, "xgboost.json")
    if os.path.exists(path):
        model = xgboost.XGBClassifier()
        model.load_model(path)
        return model
    os.makedirs(model_dir, exist_ok=True)
    params, _, model = stage2.select_and_fit(train, features, GPU, "pipeline final xgboost")
    model.save_model(path)
    with open(os.path.join(model_dir, "xgboost_params.json"), "w") as file:
        json.dump(params, file, indent=1)
    return model


def tabpfn_files(matching):
    model_dir = os.path.join(OUT_DIR, "models", matching)
    return os.path.join(model_dir, "tabpfn.tabpfn_fit"), os.path.join(model_dir, "tabpfn_inputs.json")


def save_scores(name, match_id, new, proba):
    out = os.path.join(OUT_DIR, match_id, f"scores_{name}.csv")
    pd.DataFrame({"runId": new.runId, "proba": proba}).to_csv(out, index=False)
    print(f"[{name}] saved {out}", flush=True)


def main(name, match_id):
    """Scores the candidates of the new match with one model."""
    matching = stage2.config.GT_MATCHING
    model_path, inputs_path = tabpfn_files(matching)
    if name == "tabpfn" and os.path.exists(model_path) and os.path.exists(inputs_path):
        from tabpfn.model_loading import load_fitted_tabpfn_model

        with open(inputs_path) as file:
            inputs = json.load(file)
        new = load_new(match_id, inputs["features"], inputs["categories"])
        print(
            f"[{name}] fitted model loaded from {model_path}; scoring {len(new)} candidates of {match_id}", flush=True
        )
        X_new, _ = compare.encoded_features(new, inputs["features"])
        model = load_fitted_tabpfn_model(model_path, device=f"cuda:{GPU}")
        save_scores(name, match_id, new, model.predict_proba(X_new)[:, 1])
        return

    train, features = stage2.load_candidates()
    categories = {col: train[col].cat.categories.tolist() for col in stage2.CATEGORICAL_COLS}
    new = load_new(match_id, features, categories)
    print(
        f"[{name}] training: {len(train)} candidates of {train.match_id.nunique()} matches ({matching} labels); "
        f"scoring {len(new)} candidates of {match_id}",
        flush=True,
    )
    if name == "xgboost":
        proba = xgboost_model(train, features, matching).predict_proba(new[features])[:, 1]
    else:
        valid = stage2.label_mask(train)
        X, categorical = compare.encoded_features(train, features)
        X_new, _ = compare.encoded_features(new, features)
        model = compare.foundation_model(name, GPU, categorical).fit(X[valid], train["is_gt"][valid])
        if name == "tabpfn":
            from tabpfn.model_loading import save_fitted_tabpfn_model

            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            with open(inputs_path, "w") as file:
                json.dump({"features": features, "categories": categories}, file, indent=1)
            # File name only: on loading, TabPFN looks for its weights in the cache folder of the current user.
            model.model_path = os.path.basename(str(model.model_path))
            save_fitted_tabpfn_model(model, model_path)
            print(
                f"[{name}] fitted on {int(valid.sum())} candidates (ignored segments excluded), saved to {model_path}",
                flush=True,
            )
        proba = model.predict_proba(X_new)[:, 1]
    save_scores(name, match_id, new, proba)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
