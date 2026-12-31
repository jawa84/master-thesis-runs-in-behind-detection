"""TabPFN scores for every segment of the held-out match, without the pre-filter.

Usage (environment ``tabpfn``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python no_prefilter_score_tabpfn.py [gpu]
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

CHUNK = 10000  # rows per predict call; test rows attend only to the context, so chunks change no score


def all_segments(candidates, features):
    """Every segment of the evaluated halves, coded like the candidates (same categories)."""
    df = pd.read_csv(stage2.config.ALL_FEATURES_EVAL_FILE, low_memory=False)
    for col in stage2.CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col], categories=candidates[col].cat.categories)
    for col in features:
        if col not in stage2.CATEGORICAL_COLS and (df[col].dtype == bool or df[col].dtype == object):
            df[col] = df[col].astype(float)
    df["is_candidate"] = df.runId.isin(set(candidates.runId))
    return df


def main(gpu):
    """Scores all segments of every held-out match and writes them after each fold."""
    candidates, features = stage2.load_candidates()
    X, categorical = compare.encoded_features(candidates, features)
    y, valid = candidates["is_gt"], np.asarray(stage2.label_mask(candidates))
    full = all_segments(candidates, features)
    X_full, _ = compare.encoded_features(full, features)
    reference = pd.read_csv(os.path.join(compare.OUTPUT_DIR, "tabpfn_predictions.csv"))
    out_dir = os.path.join(compare.OUTPUT_DIR, "no_prefilter")
    os.makedirs(out_dir, exist_ok=True)
    parts = []
    for outer in sorted(candidates.match_id.unique()):
        started = time.time()
        train = (candidates.match_id != outer).to_numpy()
        model = compare.foundation_model("tabpfn", gpu, categorical).fit(X[train & valid], y[train & valid])
        rows = np.where(full.match_id == outer)[0]
        proba = np.concatenate(
            [model.predict_proba(X_full.iloc[rows[i : i + CHUNK]])[:, 1] for i in range(0, len(rows), CHUNK)]
        )
        part = pd.DataFrame(
            {
                "outer_match": outer,
                "runId": full.runId.iloc[rows].to_numpy(),
                "proba": proba,
                "is_candidate": full.is_candidate.iloc[rows].to_numpy(),
            }
        )
        ref = reference[(reference.outer_match == outer) & (reference.split == "outer")].set_index("runId").proba
        cand = part[part.is_candidate].set_index("runId").proba
        print(
            f"{outer}: scored {len(part)} segments ({int(part.is_candidate.sum())} candidates) in "
            f"{time.time() - started:.0f}s; candidates vs evaluation predictions max diff "
            f"{np.abs(cand.reindex(ref.index) - ref).max():.2e}",
            flush=True,
        )
        parts.append(part)
        pd.concat(parts).to_csv(os.path.join(out_dir, "tabpfn_all_segments.csv"), index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
