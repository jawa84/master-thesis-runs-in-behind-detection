"""Pipeline step 3c: scores the candidates of a new match with the GNN trained on all annotated matches.

Training: all graph segments of the four annotated matches (labels of RIB_GT_MATCHING), mean of N_SEEDS models, as
in src_GNN/train.py. Pretrained variants start from the final encoder of src_GNN/pretrain.py, which never saw the
test match J03WOY. Epochs and learning rate come from pipeline_config.json. The trained models are cached in
data/results/pipeline/models/<matching>/<variant>_epochs<e>_lr<lr>/ on the first run and loaded afterwards; delete
the folder to retrain. On the first run, the graphs of the new match (step3b_graphs.py) are appended to the training
graphs as test rows; their placeholder labels are not used. Only variants without tabular input are supported.

Usage (environment ``gnn``):
    python step3c_gnn.py <variant> <match_id> [epochs lr]

Output: data/results/pipeline/<match_id>/scores_<variant>.csv (runId, proba)
"""

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src_GNN")
import train

OUT_DIR = f"{ROOT}/data/results/pipeline"


def main(variant, match_id, epochs=None, lr=None):
    """Trains or loads the models and writes the scores of the candidates."""
    settings = train.VARIANTS[variant]
    if settings["tabular"]:
        sys.exit("tabular GNN variants are not supported in the pipeline")
    new = np.load(os.path.join(OUT_DIR, match_id, f"graphs_{match_id}.npz"))
    epochs = int(epochs or settings["epochs"])
    lr = float(lr or train.LEARNING_RATE)
    encoder = os.path.join(train.PRETRAINED_DIR, "encoder_final.pt") if settings.get("pretrained") else None
    # Trained once per setting, then loaded.
    model_dir = os.path.join(
        OUT_DIR, "models", os.environ.get("RIB_GT_MATCHING", "coverIoU"), f"{variant}_epochs{epochs}_lr{lr:g}"
    )
    cached = all(os.path.exists(os.path.join(model_dir, f"seed{s}.pt")) for s in range(train.N_SEEDS))
    if cached:  # only the graphs of the new match are needed
        graphs = {key: new[key] for key in ("nodes", "steps", "node_mask", "step_mask", "runId")}
        train_index = None
        test_index = np.arange(len(graphs["runId"]))
        print(f"[{variant}] models loaded from {model_dir}; scoring {len(test_index)} candidates", flush=True)
    else:  # train on the four annotated matches; the new graphs are appended as test rows
        graphs = train.load_graphs()
        train_index = train.training_runs(graphs, sorted(set(graphs["match_id"])), variant)
        n_old = len(graphs["runId"])
        for key in ("nodes", "steps", "node_mask", "step_mask", "runId"):
            graphs[key] = np.concatenate([graphs[key], new[key]])
        for key, fill in (("is_gt", 0), ("match_id", match_id), ("is_candidate", True), ("gt_ignore", False)):
            graphs[key] = np.concatenate([graphs[key], np.full(len(new["runId"]), fill, dtype=graphs[key].dtype)])
        test_index = np.arange(n_old, len(graphs["runId"]))
        print(
            f"[{variant}] training data: {len(train_index)} graph runs "
            f"({int(graphs['is_gt'][train_index].sum())} GT), {train.N_SEEDS} seeds, epochs {epochs}, lr {lr}, "
            f"encoder {encoder}; scoring {len(test_index)} candidates; models trained and saved to {model_dir}",
            flush=True,
        )
    device = "cuda:" + os.environ.get("PIPELINE_GPU", "0")
    proba = train.fit_predict_seeds(graphs, None, train_index, test_index, device, epochs, encoder, lr, model_dir)
    out = os.path.join(OUT_DIR, match_id, f"scores_{variant}.csv")
    pd.DataFrame({"runId": graphs["runId"][test_index], "proba": proba}).to_csv(out, index=False)
    print(f"[{variant}] saved {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
