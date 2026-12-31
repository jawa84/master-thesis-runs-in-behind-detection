"""Feature importance of XGBoost, held-out and on the training data.

Usage (environment ``xgboost``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python xgboost_importance.py [gpu]
"""

import ast
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
_spec = importlib.util.spec_from_file_location("imp", Path(__file__).with_name("tabpfn_importance.py"))
imp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(imp)
compare, stage2, feature_group = imp.compare, imp.stage2, imp.feature_group

REPEATS_FEATURE, REPEATS_GROUP = imp.REPEATS_FEATURE, imp.REPEATS_GROUP


def fold_params():
    """Parameters chosen per outer fold, from the log of compare_models.py."""
    text = open(os.path.join(compare.OUTPUT_DIR, "xgboost.log")).read()
    return {m: ast.literal_eval(p) for m, p in re.findall(r"\[xgboost\] (\w+) done in \d+s (\{.*\})", text)}


def mean_abs_shap(model, X, features, groups):
    """Mean absolute SHAP value per feature and per group (contributions summed per row within a group)."""
    contrib = model.get_booster().predict(xgboost.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]
    per_feature = pd.Series(np.abs(contrib).mean(axis=0), index=features)
    by_group = pd.DataFrame(contrib, columns=features).T.groupby(groups).sum().T
    return per_feature, by_group.abs().mean(axis=0)


def main(gpu):
    """Computes the three views in every fold and writes the tables."""
    df, features = stage2.load_candidates()
    y, valid = df["is_gt"].to_numpy(), np.asarray(stage2.label_mask(df))
    groups = pd.Series({f: feature_group(f) for f in features})
    params = fold_params()
    reference = pd.read_csv(os.path.join(compare.OUTPUT_DIR, "xgboost_predictions.csv"))
    out_dir = os.path.join(compare.OUTPUT_DIR, "importance")
    os.makedirs(out_dir, exist_ok=True)
    rows_f, rows_g = [], []
    for outer in sorted(df.match_id.unique()):
        train = (df.match_id != outer).to_numpy()
        fit = df[train & valid]
        model = stage2.make_model(params[outer], fit["is_gt"], gpu)
        model.fit(fit[features], fit["is_gt"])
        model.get_booster().set_param({"device": "cpu"})  # predictions and SHAP on the CPU
        X_test = df.loc[~train, features].reset_index(drop=True)
        y_test, counted = y[~train], valid[~train]
        base_proba = model.predict_proba(X_test)[:, 1]
        ref = reference[(reference.outer_match == outer) & (reference.split == "outer")].set_index("runId").proba
        diff = np.abs(ref.reindex(df.runId[~train]).to_numpy() - base_proba).max()
        base = average_precision_score(y_test[counted], base_proba[counted])
        print(
            f"{outer}: params {params[outer]}, held-out AP {base:.3f} (max diff to the evaluation {diff:.2e})",
            flush=True,
        )
        rng = np.random.default_rng(0)

        def drop(columns, repeats):
            """Mean drop of the held-out AP when the columns are shuffled together."""
            aps = []
            for _ in range(repeats):
                shuffled = X_test.copy()
                order = rng.permutation(len(shuffled))
                for c in columns:
                    shuffled[c] = X_test[c].to_numpy()[order]
                    if c in stage2.CATEGORICAL_COLS:
                        shuffled[c] = pd.Categorical(shuffled[c], categories=X_test[c].cat.categories)
                aps.append(average_precision_score(y_test[counted], model.predict_proba(shuffled)[:, 1][counted]))
            return base - np.mean(aps)

        shap_train_f, shap_train_g = mean_abs_shap(model, fit[features], features, groups)
        shap_test_f, shap_test_g = mean_abs_shap(model, X_test, features, groups)
        gain = pd.Series(model.get_booster().get_score(importance_type="total_gain")).reindex(features).fillna(0)
        gain = gain / gain.sum()
        gain_g = gain.groupby(groups).sum()
        for group, cols in groups.groupby(groups):
            rows_g.append(
                dict(
                    outer_match=outer,
                    group=group,
                    n_features=len(cols),
                    heldout_perm_ap_drop=drop(list(cols.index), REPEATS_GROUP),
                    shap_train=shap_train_g[group],
                    shap_heldout=shap_test_g[group],
                    gain_share=gain_g[group],
                )
            )
        for f in features:
            rows_f.append(
                dict(
                    outer_match=outer,
                    feature=f,
                    group=groups[f],
                    heldout_perm_ap_drop=drop([f], REPEATS_FEATURE),
                    shap_train=shap_train_f[f],
                    shap_heldout=shap_test_f[f],
                    gain_share=gain[f],
                )
            )
        print("  done", flush=True)
    for name, rows, key in (("groups", rows_g, ["group", "n_features"]), ("features", rows_f, ["feature", "group"])):
        per_fold = pd.DataFrame(rows)
        per_fold.to_csv(os.path.join(out_dir, f"xgboost_{name}_per_fold.csv"), index=False)
        table = per_fold.groupby(key)[["heldout_perm_ap_drop", "shap_train", "shap_heldout", "gain_share"]].mean()
        table["heldout_perm_std"] = per_fold.groupby(key).heldout_perm_ap_drop.std()
        table = table.reset_index().sort_values("heldout_perm_ap_drop", ascending=False).round(4)
        table.to_csv(os.path.join(out_dir, f"xgboost_{name}.csv"), index=False)
        print(f"\nXGBoost importance ({name}), mean over 4 folds:")
        print(table.head(25).to_string(index=False))
        rank = table[["heldout_perm_ap_drop", "shap_train", "shap_heldout", "gain_share"]].corr(method="spearman")
        print(f"Spearman rank correlation between the views ({name}):\n{rank.round(2).to_string()}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
