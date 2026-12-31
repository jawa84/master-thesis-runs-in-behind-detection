"""TabPFN with other random seeds, for the seed spread (the evaluation uses random_state=42).

Usage (environment ``tabpfn``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python seed_spread_tabpfn.py <gpu>
"""

import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)

SEEDS = [42, 0, 1]


def main(gpu):
    """Predicts with every seed and compares seed 42 with the evaluation."""
    out_dir = os.path.join(compare.OUTPUT_DIR, "seeds")
    os.makedirs(out_dir, exist_ok=True)
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    for seed in SEEDS:

        def model(name, gpu, categorical, seed=seed):
            """TabPFN with the given seed, in place of compare_models.foundation_model."""
            return TabPFNClassifier.create_default_for_version(
                ModelVersion.V3_5, device=f"cuda:{gpu}", categorical_features_indices=categorical, random_state=seed
            )

        compare.foundation_model = model
        df, _ = compare.stage2.load_candidates()
        folds = [compare.predict_fold("tabpfn", gpu, m) for m in sorted(df["match_id"].unique())]
        pd.concat(folds).to_csv(os.path.join(out_dir, f"tabpfn_seed{seed}_predictions.csv"), index=False)
        print(f"seed {seed} done", flush=True)
    keys = ["outer_match", "split", "runId"]
    ref = pd.read_csv(os.path.join(compare.OUTPUT_DIR, "tabpfn_predictions.csv")).set_index(keys)["proba"]
    new = pd.read_csv(os.path.join(out_dir, "tabpfn_seed42_predictions.csv")).set_index(keys)["proba"]
    print(f"check: seed 42 vs evaluation predictions, max abs diff {(new.reindex(ref.index) - ref).abs().max():.2e}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
