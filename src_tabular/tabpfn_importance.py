"""Held-out permutation importance of the tabular features for TabPFN.

Usage (environment ``tabpfn``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python tabpfn_importance.py [gpu]
"""

import importlib.machinery
import importlib.util
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent))
if importlib.util.find_spec("xgboost") is None:
    _stub = types.ModuleType("xgboost")
    _stub.XGBClassifier = None
    _stub.__spec__ = importlib.machinery.ModuleSpec("xgboost", None)
    sys.modules["xgboost"] = _stub
_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2 = compare.stage2

REPEATS_FEATURE = 3
REPEATS_GROUP = 5


def feature_group(name):
    """Kind of information a feature carries (checked in this order)."""
    rules = [
        ("defensive line", ("line_", "crossed_line", "beyond_line", "n_opp_ahead", "n_opp_passed")),
        ("opponent reaction", ("nearest_opp_", "_opp_delta_v", "opp_retreat", "n_opp_retreating")),
        ("possession", ("possession", "poss_")),
        ("ball status", ("ball_alive", "alive_frac")),
        ("ball / runner relation", ("ball_distance", "ball_near", "ball_x_rel", "A_dist_runner_ball", "A_runner_")),
        ("goal distance", ("goal_distance", "goalLine")),
        (
            "players around (density)",
            (
                "nearest_opponent",
                "opponents_within",
                "teammates_within",
                "all_players",
                "weighted_opponent",
                "local_density",
                "distance_weighted",
                "opponent_distance",
            ),
        ),
        ("acceleration", ("accel",)),
        ("metabolic power", ("metaPower",)),
        ("speed", ("vel", "speed_category")),
        ("direction / shape", ("angle", "lateral", "longitudinal", "steepness", "run_shape", "linearity")),
        ("length (duration, distance)", ("duration_s", "distance_m")),
        ("pitch zone / position", ("position", "zone_", "third_", "lane_")),
    ]
    for group, keys in rules:
        if any(k in name for k in keys):
            return group
    return "other"


def held_out_ap(model, X_test, y, counted):
    return average_precision_score(y[counted], model.predict_proba(X_test)[:, 1][counted])


def main(gpu):
    """Computes the importance of every group and feature in every fold and writes the tables."""
    df, features = stage2.load_candidates()
    X, categorical = compare.encoded_features(df, features)
    y, valid = df["is_gt"].to_numpy(), np.asarray(stage2.label_mask(df))
    groups = pd.Series({f: feature_group(f) for f in features})
    out_dir = os.path.join(compare.OUTPUT_DIR, "importance")
    os.makedirs(out_dir, exist_ok=True)
    reference = pd.read_csv(os.path.join(compare.OUTPUT_DIR, "tabpfn_predictions.csv"))
    rows_f, rows_g = [], []
    for outer in sorted(df.match_id.unique()):
        started = time.time()
        train = (df.match_id != outer).to_numpy()
        test = ~train
        model = compare.foundation_model("tabpfn", gpu, categorical).fit(X[train & valid], y[train & valid])
        X_test, y_test, counted = X[test].reset_index(drop=True), y[test], valid[test]
        base_proba = model.predict_proba(X_test)[:, 1]
        ref = reference[(reference.outer_match == outer) & (reference.split == "outer")].set_index("runId").proba
        same = np.abs(ref.reindex(df.runId[test]).to_numpy() - base_proba).max()
        base = average_precision_score(y_test[counted], base_proba[counted])
        print(f"{outer}: held-out AP {base:.3f} (max diff to the evaluation predictions {same:.2e})", flush=True)
        rng = np.random.default_rng(0)

        def drop(columns, repeats):
            """Mean drop of the held-out AP when the columns are shuffled together."""
            aps = []
            for _ in range(repeats):
                shuffled = X_test.copy()
                order = rng.permutation(len(shuffled))
                shuffled[columns] = X_test[columns].to_numpy()[order]
                aps.append(held_out_ap(model, shuffled, y_test, counted))
            return base - np.mean(aps)

        for group, cols in groups.groupby(groups):
            rows_g.append(
                dict(
                    outer_match=outer,
                    group=group,
                    n_features=len(cols),
                    ap_drop=drop(list(cols.index), REPEATS_GROUP),
                    base_ap=base,
                )
            )
        print(f"  groups done ({time.time() - started:.0f}s)", flush=True)
        for f in features:
            rows_f.append(
                dict(outer_match=outer, feature=f, group=groups[f], ap_drop=drop([f], REPEATS_FEATURE), base_ap=base)
            )
        print(f"  features done ({time.time() - started:.0f}s)", flush=True)
        for name, rows in (("groups", rows_g), ("features", rows_f)):
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"tabpfn_{name}_per_fold.csv"), index=False)
    for name, rows, key in (("groups", rows_g, ["group", "n_features"]), ("features", rows_f, ["feature", "group"])):
        table = pd.DataFrame(rows).groupby(key).ap_drop.agg(["mean", "std", "min", "max"]).reset_index()
        table = table.sort_values("mean", ascending=False).round(4)
        table.to_csv(os.path.join(out_dir, f"tabpfn_{name}.csv"), index=False)
        print(f"\nTabPFN permutation importance ({name}), drop of held-out AP, mean over 4 folds:")
        print(table.head(25).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
