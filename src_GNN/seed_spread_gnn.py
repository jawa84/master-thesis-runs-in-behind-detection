"""Single-seed predictions of the GNN of the final ensemble (gnn_all_pre_tuned), for the seed spread.

Usage (environment ``gnn``):
    RIB_GT_MATCHING=coverIoU python seed_spread_gnn.py
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importance
import train

VARIANT = "gnn_all_pre_tuned"
MATCHING = os.environ.get("RIB_GT_MATCHING", "coverIoU")
ROOT = REPO_ROOT
OUTER_MODELS = f"{ROOT}/data/results/gnn/importance_models/{MATCHING}"
INNER_MODELS = f"{ROOT}/data/results/gnn/seed_models/{MATCHING}"
OUT_DIR = os.path.join(train.COMPARE_DIR, "seeds")


def fold(outer, gpu):
    """Single-seed inner and outer predictions of one outer fold."""
    device = f"cuda:{gpu}"
    graphs = train.load_graphs()
    match, candidate = graphs["match_id"], graphs["is_candidate"]
    training = sorted(set(match) - {outer})
    encoder = os.path.join(train.PRETRAINED_DIR, f"encoder_without_{outer}.pt")
    outer_test = np.where((match == outer) & candidate)[0]
    epochs, lr = importance.fold_params(outer)
    frames = []
    for seed in range(train.N_SEEDS):

        def rows(index, split, proba, seed=seed):
            """Prediction rows in the format of compare_models.py, with the seed."""
            return pd.DataFrame(
                {
                    "seed": seed,
                    "outer_match": outer,
                    "split": split,
                    "runId": graphs["runId"][index],
                    "match_id": match[index],
                    "is_gt": graphs["is_gt"][index],
                    "proba": proba,
                }
            )

        for inner in training:
            inner_train = train.training_runs(graphs, [m for m in training if m != inner], VARIANT)
            inner_test = np.where((match == inner) & candidate)[0]
            path = os.path.join(INNER_MODELS, outer, f"inner_{inner}_seed{seed}.pt")
            frames.append(
                rows(
                    inner_test,
                    "inner",
                    train.fit_predict(graphs, None, inner_train, inner_test, device, seed, epochs, encoder, lr, path),
                )
            )
            print(f"{outer} seed {seed} inner {inner} done", flush=True)
        path = os.path.join(OUTER_MODELS, outer, f"seed{seed}.pt")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        frames.append(
            rows(
                outer_test,
                "outer",
                train.fit_predict(
                    graphs,
                    None,
                    train.training_runs(graphs, training, VARIANT),
                    outer_test,
                    device,
                    seed,
                    epochs,
                    encoder,
                    lr,
                    path,
                ),
            )
        )
    return pd.concat(frames)


def main():
    """Runs all folds in parallel, writes one file per seed and checks the seed mean."""
    matches = ["J03WMX", "J03WN1", "J03WOH", "J03WQQ"]
    context = torch.multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(matches), mp_context=context) as pool:
        jobs = [pool.submit(fold, m, train.GPUS[i % len(train.GPUS)]) for i, m in enumerate(matches)]
        result = pd.concat([job.result() for job in jobs])

    os.makedirs(OUT_DIR, exist_ok=True)
    for seed, part in result.groupby("seed"):
        part.drop(columns="seed").to_csv(os.path.join(OUT_DIR, f"{VARIANT}_seed{seed}_predictions.csv"), index=False)
    keys = ["outer_match", "split", "runId"]
    mean = result.groupby(keys)["proba"].mean()
    reference = pd.read_csv(os.path.join(train.COMPARE_DIR, f"{VARIANT}_predictions.csv")).set_index(keys)["proba"]
    diff = (mean.reindex(reference.index) - reference).abs()
    print(
        f"check: 3-seed mean vs evaluation predictions, max abs diff {diff.max():.2e} "
        f"(inner {diff.xs('inner', level='split').max():.2e}, outer {diff.xs('outer', level='split').max():.2e})"
    )


if __name__ == "__main__":
    main()
