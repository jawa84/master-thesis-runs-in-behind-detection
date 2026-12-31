"""Trains the graph transformer leave-one-match-out, in the same way as compare_models.py.

For every held-out match:
    inner: leave-one-match-out over the three training matches gives out-of-fold scores for the thresholds
    outer: a model trained on the three training matches scores the held-out match
The scores are for the candidates of the pre-filter only. Every fit averages N_SEEDS models. The predictions are
written to compare/<variant>_predictions.csv, which the report of compare_models.py reads.

Variants (VARIANTS):
    gnn: trained on the candidates of the training matches
    gnn_all: trained on all graph segments of the training matches (build_graphs.candidate_runs)
    gnn_all_tab: gnn_all with the tabular features of XGBoost in the head
    gnn_all_pre: gnn_all with the encoder of the self-supervised pretraining (pretrain.py), one encoder per outer
        fold, pretrained without the held-out match
    gnn_all_pre_tuned: gnn_all_pre with epochs and learning rate chosen per outer fold by the best inner average
        precision

Usage (environment ``gnn``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python train.py <variant> [<variant> ...]
    RIB_GT_MATCHING=coverIoU python train.py --smoke <variant>    one short fit, to check the setup
"""

import ast
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from model import RunGraphTransformer
from sklearn.metrics import average_precision_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{PROJECT_ROOT}/src_features/features")
import config

GRAPH_DIR = config.GNN_GRAPH_DIR
STAGE2_SCRIPT = f"{PROJECT_ROOT}/src_tabular/xgboost_classifier.py"
COMPARE_DIR = os.path.join(config.STAGE2_OUTPUT_DIR, "compare")


def stage2_constant(name):
    """Reads a constant from xgboost_classifier.py without importing it (it imports xgboost)."""
    with open(STAGE2_SCRIPT) as file:
        tree = ast.parse(file.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


# Same candidates and tabular features as the tabular models.
CANDIDATES_FILE = config.CANDIDATES_FILE
ALL_RUNS_FILE = config.ALL_FEATURES_EVAL_FILE
TABULAR_DROP_COLS = stage2_constant("DROP_COLS")
TABULAR_CATEGORICAL_COLS = stage2_constant("CATEGORICAL_COLS")
GPUS = [0, 1]
JOBS_PER_GPU = 2

VARIANTS = {
    "gnn": dict(train_on="candidates", tabular=False, epochs=30),
    # About nine times more segments than the candidates, so fewer epochs.
    "gnn_all": dict(train_on="all", tabular=False, epochs=10),
    "gnn_all_tab": dict(train_on="all", tabular=True, epochs=10),
    "gnn_all_pre": dict(train_on="all", tabular=False, epochs=10, pretrained=True),
    "gnn_all_pre_tuned": dict(
        train_on="all",
        tabular=False,
        epochs=10,
        pretrained=True,
        grid=[dict(epochs=e, lr=lr) for e in (10, 20) for lr in (1e-3, 3e-4)],
    ),
}
PRETRAINED_DIR = os.path.join(config.GNN_DIR, "pretrained_without_J03WOY")  # pretrain.OUTPUT_DIR
ENCODER_LR_FACTOR = 0.3  # the pretrained encoder is fine-tuned with a lower learning rate than the new parts
NEW_PARTS = ("head.", "time_pool.", "tabular.")  # not pretrained
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
N_SEEDS = 3
MODEL_ARGS = dict(dim=64, heads=4, layers=3, dropout=0.1)
POSITION_NOISE = 0.005  # about 0.25 m in x
TABULAR_CLIP = 5.0  # standardised tabular values are clipped to +-5


def load_graphs():
    """All graph segments, with the flags is_candidate (candidate of the pre-filter) and gt_ignore."""
    parts = []
    for match_file in sorted(f for f in os.listdir(GRAPH_DIR) if f.startswith("graphs_")):
        data = np.load(os.path.join(GRAPH_DIR, match_file))
        parts.append({key: data[key] for key in ("nodes", "steps", "node_mask", "step_mask", "runId", "is_gt")})
        parts[-1]["match_id"] = np.full(len(data["runId"]), match_file[len("graphs_") : -len(".npz")])
    graphs = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    candidates = pd.read_csv(CANDIDATES_FILE, usecols=["runId"])["runId"]
    missing = ~candidates.isin(graphs["runId"])
    if missing.any():
        raise ValueError(f"{missing.sum()} candidates have no graph; rebuild with build_graphs.py")
    graphs["is_candidate"] = np.isin(graphs["runId"], candidates)
    # Ignored segments are not trained on (xgboost_classifier.label_mask).
    graphs["gt_ignore"] = np.zeros(len(graphs["runId"]), dtype=bool)
    if "gt_ignore" in pd.read_csv(ALL_RUNS_FILE, nrows=0).columns:
        ignore = pd.read_csv(ALL_RUNS_FILE, usecols=["runId", "gt_ignore"]).set_index("runId")["gt_ignore"]
        graphs["gt_ignore"] = ignore.reindex(graphs["runId"]).fillna(0).to_numpy() == 1
    return graphs


def load_tabular(run_ids):
    """Tabular features of the segments (columns of XGBoost), categorical columns one-hot. May contain NaN."""
    table = pd.read_csv(ALL_RUNS_FILE, low_memory=False).set_index("runId").loc[run_ids]
    # XGBoost sees the columns of the candidate file; the feature table can have more.
    candidate_columns = pd.read_csv(CANDIDATES_FILE, nrows=0).columns
    columns = [c for c in table.columns if c not in TABULAR_DROP_COLS and c in candidate_columns]
    categorical = [c for c in columns if c in TABULAR_CATEGORICAL_COLS]
    numeric = table[[c for c in columns if c not in categorical]].astype(float)
    dummies = pd.get_dummies(table[categorical].astype(str), dtype=float)
    return pd.concat([numeric, dummies], axis=1).to_numpy(dtype=np.float32)


def standardize(tabular, train_index):
    """Fills with the median and standardises, with statistics of the training segments only."""
    median = np.nanmedian(tabular[train_index], axis=0)
    filled = np.where(np.isnan(tabular), np.nan_to_num(median), tabular)
    mean, std = filled[train_index].mean(axis=0), filled[train_index].std(axis=0)
    return np.clip((filled - mean) / np.where(std > 0, std, 1), -TABULAR_CLIP, TABULAR_CLIP).astype(np.float32)


def to_device(graphs, index, device):
    return [torch.as_tensor(graphs[key][index], device=device) for key in ("nodes", "steps", "node_mask", "step_mask")]


def augment(nodes):
    """Mirrors the pitch left/right at random and adds small position noise."""
    flip = torch.rand(nodes.shape[0], 1, 1, device=nodes.device) < 0.5
    sign = torch.ones(nodes.shape[-1], device=nodes.device, dtype=nodes.dtype)
    sign[[1, 3]] = -1  # y and vy
    nodes = torch.where(flip.unsqueeze(-1), nodes * sign, nodes)
    nodes[..., 0:2] += POSITION_NOISE * torch.randn_like(nodes[..., 0:2])
    return nodes


def fit_predict(graphs, tabular, train_index, test_index, device, seed, epochs, encoder=None, lr=None, model_path=None):
    """Trains one model and scores the test segments.

    Args:
        graphs: Output of load_graphs.
        tabular: Tabular features of all segments, or None.
        train_index: Training segments.
        test_index: Segments to score.
        device: Torch device.
        seed: Random seed.
        epochs: Number of epochs.
        encoder: Path of a pretrained encoder, or None.
        lr: Learning rate (default LEARNING_RATE).
        model_path: Used by the pipeline: if the file exists, the model is loaded from it instead of trained;
            otherwise it is trained and saved there.

    Returns:
        The scores of the test segments.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if tabular is not None:
        scaled = standardize(tabular, train_index)
        train_tab = torch.as_tensor(scaled[train_index], device=device)
        test_tab = torch.as_tensor(scaled[test_index], device=device)
    model = RunGraphTransformer(
        graphs["nodes"].shape[-1],
        graphs["steps"].shape[-1],
        graphs["nodes"].shape[1],
        **MODEL_ARGS,
        tabular_features=0 if tabular is None else tabular.shape[1],
    ).to(device)
    if model_path is not None and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        train_model(model, graphs, train_index, device, epochs, encoder, lr, None if tabular is None else train_tab)
        if model_path is not None:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            torch.save(model.state_dict(), model_path)

    model.eval()
    test_nodes, test_steps, test_node_mask, test_step_mask = to_device(graphs, test_index, device)
    scores = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in torch.arange(len(test_index), device=device).split(4 * BATCH_SIZE):
            logits = model(
                test_nodes[batch].float(),
                test_steps[batch].float(),
                test_node_mask[batch],
                test_step_mask[batch],
                None if tabular is None else test_tab[batch],
            )
            scores.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(scores)


def train_model(model, graphs, train_index, device, epochs, encoder, lr, train_tab):
    """Trains the model on the training segments; with an encoder, its weights are loaded first."""
    nodes, steps, node_mask, step_mask = to_device(graphs, train_index, device)
    nodes, steps = nodes.float(), steps.float()
    y = torch.as_tensor(graphs["is_gt"][train_index], device=device).float()
    lr = LEARNING_RATE if lr is None else lr
    learning_rates = [lr]
    groups = [list(model.parameters())]
    if encoder is not None:
        state = {k: v for k, v in torch.load(encoder, map_location=device).items() if not k.startswith(NEW_PARTS)}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith(NEW_PARTS) for k in missing):
            raise ValueError(f"encoder does not fit: missing {missing}, unexpected {unexpected}")
        new = {name for name, _ in model.named_parameters() if name.startswith(NEW_PARTS)}
        groups = [
            [p for n, p in model.named_parameters() if n not in new],
            [p for n, p in model.named_parameters() if n in new],
        ]
        learning_rates = [ENCODER_LR_FACTOR * lr, lr]
    optimizer = torch.optim.AdamW(
        [{"params": g, "lr": lr} for g, lr in zip(groups, learning_rates)], weight_decay=WEIGHT_DECAY
    )
    batches_per_epoch = int(np.ceil(len(train_index) / BATCH_SIZE))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rates, total_steps=epochs * batches_per_epoch)
    pos_weight = torch.sqrt((y == 0).sum() / (y == 1).sum())

    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(train_index), device=device).split(BATCH_SIZE):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    augment(nodes[batch].clone()),
                    steps[batch],
                    node_mask[batch],
                    step_mask[batch],
                    None if train_tab is None else train_tab[batch],
                )
            loss = F.binary_cross_entropy_with_logits(logits.float(), y[batch], pos_weight=pos_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
    del nodes, steps, node_mask, step_mask


def fit_predict_seeds(graphs, tabular, train_index, test_index, device, epochs, encoder=None, lr=None, model_dir=None):
    """Mean score of N_SEEDS models; model_dir (pipeline only) caches the trained models, one file per seed."""
    return np.mean(
        [
            fit_predict(
                graphs,
                tabular,
                train_index,
                test_index,
                device,
                seed,
                epochs,
                encoder,
                lr,
                None if model_dir is None else os.path.join(model_dir, f"seed{seed}.pt"),
            )
            for seed in range(N_SEEDS)
        ],
        axis=0,
    )


def training_runs(graphs, matches, variant):
    """Indices the model trains on: all graph segments of ``matches``, or only their candidates."""
    in_matches = np.isin(graphs["match_id"], matches) & ~graphs["gt_ignore"]
    if VARIANTS[variant]["train_on"] == "candidates":
        in_matches &= graphs["is_candidate"]
    return np.where(in_matches)[0]


def fold_cache_dir(variant, graphs):
    """One folder per variant and candidate set."""
    stem = os.path.splitext(os.path.basename(CANDIDATES_FILE))[0]
    return os.path.join(COMPARE_DIR, "gnn_folds", f"{variant}_{stem}_{int(graphs['is_candidate'].sum())}")


def outer_fold(variant, outer_match, gpu):
    """Trains and predicts one held-out match and saves the fold."""
    device = f"cuda:{gpu}"
    settings = VARIANTS[variant]
    graphs = load_graphs()
    tabular = load_tabular(graphs["runId"]) if settings["tabular"] else None
    match, candidate = graphs["match_id"], graphs["is_candidate"]
    training_matches = sorted(set(match) - {outer_match})
    encoder = os.path.join(PRETRAINED_DIR, f"encoder_without_{outer_match}.pt") if settings.get("pretrained") else None
    started = time.time()

    def inner_scores(epochs, lr):
        """Out-of-fold scores of the candidates of every training match."""
        proba = {}
        for inner_match in training_matches:
            inner_train = training_runs(graphs, [m for m in training_matches if m != inner_match], variant)
            inner_test = np.where((match == inner_match) & candidate)[0]
            proba[inner_match] = (
                inner_test,
                fit_predict_seeds(graphs, tabular, inner_train, inner_test, device, epochs, encoder, lr),
            )
        return proba

    grid = settings.get("grid", [dict(epochs=settings["epochs"], lr=LEARNING_RATE)])
    best = None
    for params in grid:
        proba = inner_scores(params["epochs"], params["lr"])
        index = np.concatenate([i for i, _ in proba.values()])
        scores = np.concatenate([p for _, p in proba.values()])
        counted = ~graphs["gt_ignore"][index]
        ap = average_precision_score(graphs["is_gt"][index][counted], scores[counted]) if len(grid) > 1 else 0.0
        if len(grid) > 1:
            print(f"[{variant}] {outer_match} inner AP {ap:.3f} for {params}", flush=True)
        if best is None or ap > best[0]:
            best = (ap, params, proba)
    _, params, inner_proba = best
    outer_test = np.where((match == outer_match) & candidate)[0]
    outer_proba = fit_predict_seeds(
        graphs,
        tabular,
        training_runs(graphs, training_matches, variant),
        outer_test,
        device,
        params["epochs"],
        encoder,
        params["lr"],
    )
    print(
        f"[{variant}] {outer_match} done in {time.time() - started:.0f}s {params if len(grid) > 1 else ''}", flush=True
    )

    def rows(index, split, proba):
        """Prediction rows in the format of compare_models.py."""
        return pd.DataFrame(
            {
                "outer_match": outer_match,
                "split": split,
                "runId": graphs["runId"][index],
                "match_id": match[index],
                "is_gt": graphs["is_gt"][index],
                "proba": proba,
            }
        )

    fold = pd.concat(
        [rows(index, "inner", proba) for index, proba in inner_proba.values()]
        + [rows(outer_test, "outer", outer_proba)]
    )
    fold.to_csv(os.path.join(fold_cache_dir(variant, graphs), f"{outer_match}.csv"), index=False)
    return fold


def smoke_test(variant):
    """One epoch of one fit with J03WQQ held out."""
    graphs = load_graphs()
    settings = VARIANTS[variant]
    tabular = load_tabular(graphs["runId"]) if settings["tabular"] else None
    match = graphs["match_id"]
    train = training_runs(graphs, [m for m in sorted(set(match)) if m != "J03WQQ"], variant)
    test = np.where((match == "J03WQQ") & graphs["is_candidate"])[0]
    print(
        f"[{variant}] training on {len(train)} runs ({int(graphs['is_gt'][train].sum())} GT), "
        f"tabular {None if tabular is None else tabular.shape}"
    )
    started = time.time()
    encoder = os.path.join(PRETRAINED_DIR, "encoder_without_J03WQQ.pt") if settings.get("pretrained") else None
    proba = fit_predict(graphs, tabular, train, test, f"cuda:{GPUS[0]}", seed=0, epochs=1, encoder=encoder)
    y = graphs["is_gt"][test]
    print(
        f"1 epoch in {time.time() - started:.0f}s; held-out mean score GT {proba[y == 1].mean():.3f} "
        f"vs other {proba[y == 0].mean():.3f}"
    )


def main(variants):
    """Trains every missing fold of the variants in parallel and writes their predictions."""
    graphs = load_graphs()
    matches = sorted(set(graphs["match_id"]))
    n_gt = int(graphs["is_gt"][graphs["is_candidate"]].sum())
    print(
        f"{int(graphs['is_candidate'].sum())} candidates, {n_gt} GT, "
        f"{len(graphs['runId'])} graph runs, {N_SEEDS} seeds per fit",
        flush=True,
    )
    todo = []
    for variant in variants:
        cache = fold_cache_dir(variant, graphs)
        os.makedirs(cache, exist_ok=True)
        todo += [(variant, m) for m in matches if not os.path.exists(os.path.join(cache, f"{m}.csv"))]
    print(f"Training: {todo}", flush=True)

    context = torch.multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=JOBS_PER_GPU * len(GPUS), mp_context=context) as pool:
        jobs = [pool.submit(outer_fold, variant, m, GPUS[i % len(GPUS)]) for i, (variant, m) in enumerate(todo)]
        for job in jobs:
            job.result()

    for variant in variants:
        cache = fold_cache_dir(variant, graphs)
        predictions_file = os.path.join(COMPARE_DIR, f"{variant}_predictions.csv")
        pd.concat([pd.read_csv(os.path.join(cache, f"{m}.csv")) for m in matches]).to_csv(predictions_file, index=False)
        print(f"Saved {predictions_file}", flush=True)


if __name__ == "__main__":
    arguments = [a for a in sys.argv[1:] if a != "--smoke"]
    unknown = [a for a in arguments if a not in VARIANTS]
    if unknown or not arguments:
        sys.exit(f"Give one or more variants of {list(VARIANTS)}; unknown: {unknown}")
    if "--smoke" in sys.argv:
        smoke_test(arguments[0])
    else:
        main(arguments)
