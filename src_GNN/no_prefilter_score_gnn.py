"""Scores of the GNN of the final ensemble for all graph segments of the held-out match, not only the candidates.

Usage (environment ``gnn``):
    RIB_GT_MATCHING=coverIoU python no_prefilter_score_gnn.py [gpu]
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importance
import train

OUT = f"{importance.ROOT}/data/results/xgBoost/final/stage2_{importance.MATCHING}/compare/no_prefilter"


def main(gpu):
    """Scores the graph segments of every held-out match with its cached fold models."""
    graphs = train.load_graphs()
    parts = []
    for outer in sorted(set(graphs["match_id"])):
        model_dir = os.path.join(importance.MODEL_ROOT, outer)
        missing = [s for s in range(train.N_SEEDS) if not os.path.exists(os.path.join(model_dir, f"seed{s}.pt"))]
        if missing:
            sys.exit(f"{outer}: fold models missing ({missing}); not training new ones")
        training = sorted(set(graphs["match_id"]) - {outer})
        train_index = train.training_runs(graphs, training, importance.VARIANT)
        test_index = np.where(graphs["match_id"] == outer)[0]
        epochs, lr = importance.fold_params(outer)  # the models are loaded, not trained
        proba = train.fit_predict_seeds(
            graphs, None, train_index, test_index, f"cuda:{gpu}", epochs, None, lr, model_dir
        )
        parts.append(
            pd.DataFrame(
                {
                    "outer_match": outer,
                    "runId": graphs["runId"][test_index],
                    "proba": proba,
                    "is_candidate": graphs["is_candidate"][test_index],
                }
            )
        )
        print(
            f"{outer}: scored {len(test_index)} graph runs ({int(graphs['is_candidate'][test_index].sum())} "
            f"candidates)",
            flush=True,
        )
    os.makedirs(OUT, exist_ok=True)
    pd.concat(parts).to_csv(os.path.join(OUT, "gnn_graph_runs.csv"), index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
