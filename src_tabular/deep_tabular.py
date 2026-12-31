"""Deep tabular baselines: MLP and FT-Transformer on the candidates of the pre-filter, leave-one-match-out.

Usage (environment ``tabNet``):
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python deep_tabular.py predict ftt 0
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python deep_tabular.py report
"""

import importlib.util
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

_spec = importlib.util.spec_from_file_location("compare", Path(__file__).with_name("compare_models.py"))
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2 = compare.stage2

SEEDS = [0, 1, 2]
EVAL_EVERY = 5  # epochs between checkpoints at which the inner out-of-fold scores are recorded
BATCH_SIZE = 128
CONFIGS = {
    "mlp": [
        dict(n_layers=n, width=w, dropout=d, lr=1e-3, weight_decay=1e-5, max_epochs=100)
        for n, w, d in itertools.product([2, 3], [128, 512], [0.1, 0.3])
    ],
    "ftt": [
        dict(
            n_blocks=3,
            d_token=192,
            n_heads=8,
            attention_dropout=0.2,
            ffn_dropout=0.1,
            residual_dropout=0.0,
            lr=1e-4,
            weight_decay=1e-5,
            max_epochs=60,
        )
    ],
}
REFERENCE_MODELS = ["xgboost", "tabpfn", "tabicl", "gnn_all_pre_tuned"]  # predictions of compare_models.py
FINAL_ENSEMBLE = ("tabpfn", "gnn_all_pre_tuned")


class Preprocessor:
    """Preprocessing fitted on the training rows; gives a numeric matrix and a matrix of category indices.

    Index 0 stands for a missing or unseen category.
    """

    def __init__(self, features):
        self.categorical = [c for c in features if c in stage2.CATEGORICAL_COLS]
        self.numeric = [c for c in features if c not in self.categorical]

    def fit(self, df):
        """Fits the imputation, the missing indicators and the quantile transform."""
        from sklearn.preprocessing import QuantileTransformer

        X = df[self.numeric].to_numpy(dtype=float)
        self.median = np.nanmedian(X, axis=0)
        self.median = np.where(np.isnan(self.median), 0.0, self.median)
        self.missing_cols = np.where(np.isnan(X).any(axis=0))[0]
        self.quantile = QuantileTransformer(
            output_distribution="normal", n_quantiles=min(1000, len(df)), subsample=10**9, random_state=0
        ).fit(self._impute(X))
        self.cardinalities = [len(df[c].cat.categories) + 1 for c in self.categorical]
        return self

    def _impute(self, X):
        return np.where(np.isnan(X), self.median, X)

    def transform(self, df):
        """Numeric matrix (transformed values and missing indicators) and category indices."""
        X = df[self.numeric].to_numpy(dtype=float)
        indicators = np.isnan(X[:, self.missing_cols]).astype(float)
        numeric = np.hstack([self.quantile.transform(self._impute(X)), indicators]).astype(np.float32)
        codes = np.stack([df[c].cat.codes.to_numpy() + 1 for c in self.categorical], axis=1).astype(np.int64)
        return numeric, codes


def build_model(name, config, n_numeric, cardinalities):
    """MLP or FT-Transformer for one configuration.

    Args:
        name: "mlp" or "ftt".
        config: Configuration from CONFIGS.
        n_numeric: Number of numeric inputs.
        cardinalities: Number of categories (plus one for missing) per categorical column.

    Returns:
        The torch module; its forward takes the numeric matrix and the category indices and returns logits.
    """
    import torch
    from torch import nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.cardinalities = cardinalities
            d_in = n_numeric + sum(cardinalities)
            layers = []
            for _ in range(config["n_layers"]):
                layers += [nn.Linear(d_in, config["width"]), nn.ReLU(), nn.Dropout(config["dropout"])]
                d_in = config["width"]
            self.body = nn.Sequential(*layers, nn.Linear(d_in, 1))

        def forward(self, numeric, codes):
            onehot = [nn.functional.one_hot(codes[:, i], k).float() for i, k in enumerate(self.cardinalities)]
            return self.body(torch.cat([numeric] + onehot, dim=1)).squeeze(1)

    class ReGLU(nn.Module):
        def forward(self, x):
            a, b = x.chunk(2, dim=-1)
            return a * nn.functional.relu(b)

    class Block(nn.Module):
        def __init__(self, d, first):
            super().__init__()
            self.norm1 = nn.Identity() if first else nn.LayerNorm(d)  # no norm in the first block
            self.attention = nn.MultiheadAttention(
                d, config["n_heads"], dropout=config["attention_dropout"], batch_first=True
            )
            self.norm2 = nn.LayerNorm(d)
            hidden = int(d * 4 / 3)
            self.ffn = nn.Sequential(
                nn.Linear(d, 2 * hidden), ReGLU(), nn.Dropout(config["ffn_dropout"]), nn.Linear(hidden, d)
            )
            self.residual_dropout = nn.Dropout(config["residual_dropout"])

        def forward(self, x):
            h = self.norm1(x)
            x = x + self.residual_dropout(self.attention(h, h, h, need_weights=False)[0])
            return x + self.residual_dropout(self.ffn(self.norm2(x)))

    class FTTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            d = config["d_token"]
            self.num_weight = nn.Parameter(torch.empty(n_numeric, d))
            self.num_bias = nn.Parameter(torch.empty(n_numeric, d))
            self.cat_offsets = nn.Parameter(
                torch.tensor([0] + list(np.cumsum(cardinalities)[:-1])), requires_grad=False
            )
            self.cat_embedding = nn.Embedding(sum(cardinalities), d)
            self.cat_bias = nn.Parameter(torch.empty(len(cardinalities), d))
            self.cls = nn.Parameter(torch.empty(1, 1, d))
            bound = d**-0.5
            for p in (self.num_weight, self.num_bias, self.cat_bias, self.cls, self.cat_embedding.weight):
                nn.init.uniform_(p, -bound, bound)
            self.blocks = nn.ModuleList([Block(d, i == 0) for i in range(config["n_blocks"])])
            self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

        def forward(self, numeric, codes):
            tokens = numeric.unsqueeze(-1) * self.num_weight + self.num_bias
            cat = self.cat_embedding(codes + self.cat_offsets) + self.cat_bias
            x = torch.cat([self.cls.expand(len(numeric), -1, -1), tokens, cat], dim=1)
            for block in self.blocks:
                x = block(x)
            return self.head(x[:, 0]).squeeze(1)

    return MLP() if name == "mlp" else FTTransformer()


def optimizer_for(model, config):
    """AdamW without weight decay on norms, biases, tokenizer and embeddings."""
    import torch

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        exempt = p.ndim < 2 or any(k in name for k in ("norm", "num_", "cat_", "cls", "bias"))
        (no_decay if exempt else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config["lr"],
    )


def fit_predict(name, config, gpu, train_df, test_df, seed, checkpoints):
    """Trains one network.

    Returns:
        Dict epoch -> scores of ``test_df`` at each checkpoint epoch.
    """
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(f"cuda:{gpu}")
    prep = Preprocessor(compare_features).fit(train_df)
    x_num, x_cat = (torch.from_numpy(a).to(device) for a in prep.transform(train_df))
    y = torch.from_numpy(train_df["is_gt"].to_numpy(dtype=np.float32)).to(device)
    t_num, t_cat = (torch.from_numpy(a).to(device) for a in prep.transform(test_df))
    model = build_model(name, config, x_num.shape[1], prep.cardinalities).to(device)
    optimizer = optimizer_for(model, config)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        for batch in torch.randperm(len(y), generator=generator).split(BATCH_SIZE):
            batch = batch.to(device)
            optimizer.zero_grad()
            loss_fn(model(x_num[batch], x_cat[batch]), y[batch]).backward()
            optimizer.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                out[epoch] = (
                    torch.cat([torch.sigmoid(model(n, c)) for n, c in zip(t_num.split(1024), t_cat.split(1024))])
                    .cpu()
                    .numpy()
                )
    return out


def seed_mean(name, config, gpu, train_df, test_df, checkpoints):
    """Mean scores of SEEDS networks per checkpoint epoch."""
    runs = [fit_predict(name, config, gpu, train_df, test_df, seed, checkpoints) for seed in SEEDS]
    return {e: np.mean([r[e] for r in runs], axis=0) for e in checkpoints}


compare_features = None  # feature list of xgboost_classifier.load_candidates, set in predict()


def deep_fold(name, gpu, df, outer_match):
    """Inner and outer scores for one held-out match, with configuration and epochs chosen on the inner folds."""
    train = df[df["match_id"] != outer_match]
    test = df[df["match_id"] == outer_match]
    valid = stage2.label_mask(train)
    y = train["is_gt"].to_numpy()[valid]
    groups = stage2.gt_groups(train[valid])
    best = None
    for config in CONFIGS[name]:
        checkpoints = list(range(EVAL_EVERY, config["max_epochs"] + 1, EVAL_EVERY))
        inner = {e: np.zeros(len(train)) for e in checkpoints}
        for inner_match in train["match_id"].unique():
            held = (train["match_id"] == inner_match).to_numpy()
            scores = seed_mean(name, config, gpu, train[~held & valid], train[held], checkpoints)
            for e in checkpoints:
                inner[e][held] = scores[e]
        for e in checkpoints:
            proba = inner[e][valid]
            threshold = stage2.threshold_for_recall(y, proba, stage2.INNER_TARGET, groups)
            score = (stage2.precision_at(y, proba, threshold), average_precision_score(y, proba))
            if best is None or score > best[0]:
                best = (score, dict(config, epochs=e), inner[e])
    score, chosen, inner_proba = best
    outer_proba = seed_mean(name, chosen, gpu, train[valid], test, [chosen["epochs"]])[chosen["epochs"]]
    print(
        f"[{name}] {outer_match}: inner precision@{stage2.INNER_TARGET}={score[0]:.3f} AP={score[1]:.3f} "
        f"chosen {chosen}",
        flush=True,
    )
    return inner_proba, outer_proba


def predict(name, gpu):
    """Predictions of one model for all held-out matches."""
    global compare_features
    os.makedirs(compare.OUTPUT_DIR, exist_ok=True)
    df, compare_features = stage2.load_candidates()
    print(
        f"[{name}] {stage2.config.GT_MATCHING}: {len(df)} candidates, {int(df.is_gt.sum())} GT, "
        f"{len(compare_features)} features, {len(CONFIGS[name])} configs x {len(SEEDS)} seeds",
        flush=True,
    )
    folds = []
    for outer_match in sorted(df["match_id"].unique()):
        started = time.time()
        inner, outer = deep_fold(name, gpu, df, outer_match)
        train = df[df["match_id"] != outer_match]
        test = df[df["match_id"] == outer_match]
        print(f"[{name}] {outer_match} done in {time.time() - started:.0f}s", flush=True)
        folds += [
            pd.DataFrame(
                {
                    "outer_match": outer_match,
                    "split": "inner",
                    "runId": train["runId"].to_numpy(),
                    "match_id": train["match_id"].to_numpy(),
                    "is_gt": train["is_gt"].to_numpy(),
                    "proba": inner,
                }
            ),
            pd.DataFrame(
                {
                    "outer_match": outer_match,
                    "split": "outer",
                    "runId": test["runId"].to_numpy(),
                    "match_id": test["match_id"].to_numpy(),
                    "is_gt": test["is_gt"].to_numpy(),
                    "proba": outer,
                }
            ),
        ]
    pd.concat(folds).to_csv(os.path.join(compare.OUTPUT_DIR, f"{name}_predictions.csv"), index=False)


def report():
    """Evaluates the deep baselines and their ensembles with the reference models."""
    out_dir = os.path.join(compare.OUTPUT_DIR, "deep_tabular")
    os.makedirs(out_dir, exist_ok=True)
    gt_total = int(stage2.gt_units_per_match().sum())
    label_cols = [c for c in compare.LABEL_COLS if c in pd.read_csv(stage2.CANDIDATES_FILE, nrows=0).columns]
    meta = pd.read_csv(
        stage2.CANDIDATES_FILE,
        usecols=["runId", "is_gt", "start_frame", "end_frame"] + compare.run_level.KEY + label_cols,
        dtype={"gt_ann": str},
    )
    annotations = compare.run_level.load_annotations()
    names = ["mlp", "ftt"] + REFERENCE_MODELS
    loaded = {
        n: pd.read_csv(os.path.join(compare.OUTPUT_DIR, f"{n}_predictions.csv"))
        for n in names
        if os.path.exists(os.path.join(compare.OUTPUT_DIR, f"{n}_predictions.csv"))
    }
    sensitivity = []
    lines = [f"GT matching: {stage2.config.GT_MATCHING}. Deep tabular baselines vs the models of 09.", ""]
    for name in ("mlp", "ftt"):
        if name in loaded:
            lines += compare.evaluate(loaded[name], gt_total, name, meta, annotations, sensitivity) + [""]
    keys = ["outer_match", "split", "runId"]
    normalised = {n: compare.percentile_scores(p).set_index(keys) for n, p in loaded.items()}
    candidates = dict(loaded)
    for combo in [FINAL_ENSEMBLE] + [(d, "gnn_all_pre_tuned") for d in ("mlp", "ftt")] + [("tabpfn", "ftt")]:
        if all(n in loaded for n in combo):
            ens = normalised[combo[0]][["match_id", "is_gt"]].copy()
            ens["proba"] = np.mean([normalised[n]["proba"].reindex(ens.index) for n in combo], axis=0)
            candidates["ensemble " + " + ".join(combo)] = ens.reset_index()
    table, chosen, _ = compare.f1_summary(candidates, meta, annotations)
    table = table.iloc[:-1]  # without the row "selected by inner folds"
    table.round(4).to_csv(os.path.join(out_dir, "f1_inner_threshold.csv"), index=False)
    lines += [
        "Run level, F1-optimal threshold chosen on the inner folds (fully automatic path):",
        table.sort_values("f1", ascending=False).round(3).to_string(index=False),
    ]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "results.txt"), "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2], int(sys.argv[3]))
    else:
        report()
