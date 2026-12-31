"""Held-out permutation importance of the inputs of the GNN in the final ensemble (gnn_all_pre_tuned).

Usage (environment ``gnn``):
    RIB_GT_MATCHING=coverIoU python importance.py <gpu> [match ...]
"""

import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train

VARIANT = "gnn_all_pre_tuned"
REPEATS = 5
MATCHING = os.environ.get("RIB_GT_MATCHING", "coverIoU")
ROOT = REPO_ROOT
MODEL_ROOT = f"{ROOT}/data/results/gnn/importance_models/{MATCHING}"
OUT_DIR = f"{ROOT}/data/results/xgBoost/final/stage2_{MATCHING}/compare/importance"


def fold_params(outer):
    """Epochs and learning rate that the inner folds chose for this outer fold (last entry of gnn_variants.log)."""
    log = f"{REPO_ROOT}/data/results/xgBoost/final/stage2_{MATCHING}/compare/gnn_variants.log"
    with open(log) as file:
        text = file.read()
    found = re.findall(rf"\[{VARIANT}\] {outer} done in \d+s \{{'epochs': (\d+), 'lr': ([0-9.e-]+)\}}", text)
    if not found:
        raise ValueError(f"no chosen setting for {outer} in {log}")
    return int(found[-1][0]), float(found[-1][1])


NODE_FEATURES = ["x", "y", "vx", "vy", "is_runner", "is_teammate", "is_opponent", "is_ball", "is_goalkeeper"]
STEP_FEATURES = ["runner_team_has_ball", "opponent_has_ball", "ball_alive", "in_run", "time_since_start"]
NODE = {"runner": [0], "teammates": list(range(1, 11)), "opponents": list(range(11, 22)), "ball": [22]}


def parts(graphs):
    """The shuffled input parts: name -> (kind, indices)."""
    nf, sf = NODE_FEATURES, STEP_FEATURES
    idx = {name: i for i, name in enumerate(nf)}
    sidx = {name: i for i, name in enumerate(sf)}
    p = {f"node group: {g}": ("node", n) for g, n in NODE.items()}
    p["node channels: positions (x, y)"] = ("channel", [idx["x"], idx["y"]])
    p["node channels: velocities (vx, vy)"] = ("channel", [idx["vx"], idx["vy"]])
    p["node channels: role flags"] = ("channel", [idx[c] for c in nf if c.startswith("is_")])
    p["step: possession flags"] = ("step", [sidx["runner_team_has_ball"], sidx["opponent_has_ball"]])
    p["step: ball alive"] = ("step", [sidx["ball_alive"]])
    p["step: in-run flag"] = ("step", [sidx["in_run"]])
    p["step: time since start"] = ("step", [sidx["time_since_start"]])
    return p


def shuffled(graphs, test_index, kind, which, order):
    """Copy of the graphs with one part of the test segments taken from the segments in ``order``."""
    g = dict(graphs)
    src = test_index[order]
    if kind == "node":
        for key in ("nodes", "node_mask"):
            g[key] = graphs[key].copy()
            g[key][np.ix_(test_index, np.arange(graphs[key].shape[1]), which)] = graphs[key][
                np.ix_(src, np.arange(graphs[key].shape[1]), which)
            ]
    elif kind == "channel":
        g["nodes"] = graphs["nodes"].copy()
        for c in which:
            g["nodes"][test_index, :, :, c] = graphs["nodes"][src, :, :, c]
    else:
        g["steps"] = graphs["steps"].copy()
        for c in which:
            g["steps"][test_index, :, c] = graphs["steps"][src, :, c]
    return g


def main(gpu, matches):
    """Computes the importance of every part in every given fold."""
    device = f"cuda:{gpu}"
    graphs = train.load_graphs()
    names = parts(graphs)
    counted_all = ~graphs["gt_ignore"]
    reference = pd.read_csv(f"{ROOT}/data/results/xgBoost/final/stage2_{MATCHING}/compare/{VARIANT}_predictions.csv")
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for outer in matches:
        training = sorted(set(graphs["match_id"]) - {outer})
        train_index = train.training_runs(graphs, training, VARIANT)
        test_index = np.where((graphs["match_id"] == outer) & graphs["is_candidate"])[0]
        encoder = os.path.join(train.PRETRAINED_DIR, f"encoder_without_{outer}.pt")
        model_dir = os.path.join(MODEL_ROOT, outer)

        epochs, lr = fold_params(outer)

        def predict(g):
            return train.fit_predict_seeds(g, None, train_index, test_index, device, epochs, encoder, lr, model_dir)

        y, counted = graphs["is_gt"][test_index], counted_all[test_index]
        base_proba = predict(graphs)
        ref = reference[(reference.outer_match == outer) & (reference.split == "outer")].set_index("runId").proba
        diff = np.abs(ref.reindex(graphs["runId"][test_index]).to_numpy() - base_proba).max()
        base = average_precision_score(y[counted], base_proba[counted])
        print(
            f"{outer} ({epochs} epochs, lr {lr}): held-out AP {base:.3f} "
            f"(max diff to the evaluation predictions {diff:.2e})",
            flush=True,
        )
        rng = np.random.default_rng(0)
        for name, (kind, which) in names.items():
            aps = [
                average_precision_score(
                    y[counted],
                    predict(shuffled(graphs, test_index, kind, which, rng.permutation(len(test_index))))[counted],
                )
                for _ in range(REPEATS)
            ]
            rows.append(dict(outer_match=outer, part=name, ap_drop=base - np.mean(aps), base_ap=base))
            print(f"  {name:40s} AP drop {base - np.mean(aps):+.4f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"gnn_parts_per_fold_{'_'.join(matches)}.csv"), index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or ["J03WMX", "J03WN1", "J03WOH", "J03WQQ"])
