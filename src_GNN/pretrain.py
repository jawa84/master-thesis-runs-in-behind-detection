"""Self-supervised pretraining of the graph transformer encoder by trajectory forecasting.

Data: the unlabelled windows of build_pretrain_graphs.py, without the unlabelled test match J03WOY. Task: per
window, a random cut step c is drawn; the positions and velocities of all nodes (players and ball) from c on are
hidden (model.mask_token), and the model forecasts the displacement of each node from its last seen position for
the next HORIZON_STEPS steps, as a correction to "keep the last velocity".

There is one encoder per outer fold of the evaluation, pretrained without the held-out match, and one final
encoder for the pipeline. The inner matches of a fold are part of the pretraining data, without labels.

Usage (environment ``gnn``):
    python pretrain.py            all encoders, on both GPUs
    python pretrain.py --smoke    short run to check the setup

Outputs (OUTPUT_DIR): encoder_without_<match>.pt, encoder_final.pt (encoder weights without the forecasting head)
and pretrain_without_<match>.txt (validation error vs. two simple baselines)
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import RunGraphTransformer
from train import MODEL_ARGS, augment, config

GRAPH_DIR = config.GNN_DIR  # windows and encoders use no labels and are shared by all matchings
RESERVED_TEST_MATCHES = ["J03WOY"]  # test match of the pipeline, never used in the pretraining
OUTPUT_DIR = os.path.join(GRAPH_DIR, "pretrained_without_J03WOY")
FINAL = "final"  # encoder for the pipeline: all matches except the reserved ones
EVAL_MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WQQ"]  # one encoder without each of them
GPUS = [0, 1]
JOBS_PER_GPU = 2

EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
MIN_CUT_STEP = 3  # at least 0.6 s visible
HORIZON_STEPS = 10  # loss on the first 2 s after the cut; later steps stay hidden
VALIDATION_SHARE = 0.05
PITCH_SCALE_M = (52.5, 34.0)  # build_graphs.HALF_LENGTH_M, HALF_WIDTH_M
VELOCITY_SCALE_MPS = 10.0  # build_graphs.VELOCITY_SCALE_MPS
STEP_S = 0.2


def load_windows(exclude):
    """Windows of all matches except ``exclude`` and the reserved test matches."""
    parts = []
    for name in sorted(f for f in os.listdir(GRAPH_DIR) if f.startswith("pretrain_") and f.endswith(".npz")):
        if name[len("pretrain_") : -len(".npz")] in [exclude] + RESERVED_TEST_MATCHES:
            continue
        data = np.load(os.path.join(GRAPH_DIR, name))
        parts.append({key: data[key] for key in ("nodes", "steps", "node_mask", "step_mask")})
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def sample_cut(step_mask):
    """Random cut step per window, in [MIN_CUT_STEP, length - 1]."""
    length = step_mask.sum(dim=1)
    high = (length - 1).clamp(min=MIN_CUT_STEP + 1)
    return MIN_CUT_STEP + (torch.rand(len(length), device=length.device) * (high - MIN_CUT_STEP)).long()


def forecast_batch(model, head, nodes, steps, node_mask, step_mask, cut):
    """Predicted and true displacement (m) of every node at the scored steps, and where they count."""
    t = torch.arange(nodes.shape[1], device=nodes.device)
    hidden = (t[None, :] >= cut[:, None]).unsqueeze(-1).expand(-1, -1, nodes.shape[2])
    scored = hidden & (t[None, :] < (cut + HORIZON_STEPS)[:, None]).unsqueeze(-1)
    batch_index = torch.arange(len(cut), device=nodes.device)
    last_seen = nodes[batch_index, cut - 1, :, 0:2]  # (B, N, 2)
    seen_ok = node_mask[batch_index, cut - 1]  # (B, N)
    scale = nodes.new_tensor(PITCH_SCALE_M)
    target = (nodes[..., 0:2] - last_seen.unsqueeze(1)) * scale
    valid = scored & node_mask & step_mask.unsqueeze(-1) & seen_ok.unsqueeze(1)
    h = model.encode(nodes, steps, node_mask, step_mask, hidden=hidden)
    _, constant_velocity = baselines(nodes, cut)
    return constant_velocity + head(h).float() * scale, target, valid, last_seen, cut


def baselines(nodes, cut):
    """Displacement predicted by "stand still" (zero) and "keep the last velocity"."""
    batch_index = torch.arange(len(cut), device=nodes.device)
    velocity = nodes[batch_index, cut - 1, :, 2:4] * VELOCITY_SCALE_MPS  # m/s
    elapsed = (torch.arange(nodes.shape[1], device=nodes.device)[None, :] - cut[:, None] + 1) * STEP_S  # s
    constant_velocity = velocity.unsqueeze(1) * elapsed[:, :, None, None]
    return torch.zeros_like(constant_velocity), constant_velocity


def pretrain(exclude, gpu, epochs=EPOCHS, max_windows=None):
    """Pretrains one encoder without ``exclude`` and saves it (not for a smoke run with ``max_windows``).

    Returns:
        The log lines.
    """
    device = f"cuda:{gpu}"
    torch.manual_seed(0)
    data = load_windows(exclude)
    n = len(data["nodes"]) if max_windows is None else min(max_windows, len(data["nodes"]))
    order = np.random.default_rng(0).permutation(len(data["nodes"]))[:n]
    n_validation = int(VALIDATION_SHARE * n)
    validation, train = order[:n_validation], order[n_validation:]
    tensors = {key: torch.as_tensor(value, device=device) for key, value in data.items()}
    del data

    model = RunGraphTransformer(
        tensors["nodes"].shape[-1], tensors["steps"].shape[-1], tensors["nodes"].shape[1], **MODEL_ARGS
    ).to(device)
    dim = MODEL_ARGS["dim"]
    head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 2)).to(device)
    parameters = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    batches = int(np.ceil(len(train) / BATCH_SIZE))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=epochs * batches)
    train_index = torch.as_tensor(train, device=device)
    started = time.time()
    log = [f"pretraining without {exclude}: {len(train)} windows, {n_validation} for validation, {epochs} epochs"]

    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in train_index[torch.randperm(len(train_index), device=device)].split(BATCH_SIZE):
            nodes = augment(tensors["nodes"][batch].float())
            steps = tensors["steps"][batch].float()
            node_mask, step_mask = tensors["node_mask"][batch], tensors["step_mask"][batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predicted, target, valid, _, _ = forecast_batch(
                    model, head, nodes, steps, node_mask, step_mask, sample_cut(step_mask)
                )
            loss = F.smooth_l1_loss(predicted[valid], target[valid])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
        line = f"epoch {epoch + 1}: train loss {total / batches:.3f}, {time.time() - started:.0f}s; " + evaluate(
            model, head, tensors, validation, device
        )
        print(f"[without {exclude}] {line}", flush=True)
        log.append(line)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if max_windows is None:
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, encoder_name(exclude)))
        with open(os.path.join(OUTPUT_DIR, f"pretrain_without_{exclude}.txt"), "w") as file:
            file.write("\n".join(log) + "\n")
    return log


@torch.no_grad()
def evaluate(model, head, tensors, validation, device):
    """Mean displacement error (m) of players and ball over the scored steps, vs. two simple baselines.

    The cut steps are the same in every epoch (fixed seed).
    """
    model.eval()
    generator = torch.Generator(device=device).manual_seed(1)
    errors = {"model": [], "zero": [], "const_vel": [], "model_ball": [], "model_2s": [], "const_vel_2s": []}
    for batch in torch.as_tensor(validation, device=device).split(4 * BATCH_SIZE):
        nodes, steps = tensors["nodes"][batch].float(), tensors["steps"][batch].float()
        node_mask, step_mask = tensors["node_mask"][batch], tensors["step_mask"][batch]
        length = step_mask.sum(dim=1)
        high = (length - 1).clamp(min=MIN_CUT_STEP + 1)
        cut = MIN_CUT_STEP + (torch.rand(len(batch), device=device, generator=generator) * (high - MIN_CUT_STEP)).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted, target, valid, _, _ = forecast_batch(model, head, nodes, steps, node_mask, step_mask, cut)
        zero, constant_velocity = baselines(nodes, cut)
        step = torch.arange(nodes.shape[1], device=device)[None, :, None]
        last = valid & (step == (cut + HORIZON_STEPS - 1)[:, None, None])
        ball = valid.clone()
        ball[..., :-1] = False
        for name, guess, where in [
            ("model", predicted, valid),
            ("zero", zero, valid),
            ("const_vel", constant_velocity, valid),
            ("model_ball", predicted, ball),
            ("model_2s", predicted, last),
            ("const_vel_2s", constant_velocity, last),
        ]:
            errors[name].append((guess - target).norm(dim=-1)[where].float().cpu())
    mean = {name: torch.cat(values).mean().item() for name, values in errors.items()}
    return (
        f"validation error (m): model {mean['model']:.2f} | stand still {mean['zero']:.2f} | "
        f"constant velocity {mean['const_vel']:.2f} | ball {mean['model_ball']:.2f} | "
        f"at 2 s: model {mean['model_2s']:.2f} vs constant velocity {mean['const_vel_2s']:.2f}"
    )


def encoder_name(exclude):
    return "encoder_final.pt" if exclude == FINAL else f"encoder_without_{exclude}.pt"


def main():
    context = torch.multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=JOBS_PER_GPU * len(GPUS), mp_context=context) as pool:
        jobs = [
            pool.submit(pretrain, match, GPUS[i % len(GPUS)])
            for i, match in enumerate(EVAL_MATCHES + [FINAL])
            if not os.path.exists(os.path.join(OUTPUT_DIR, encoder_name(match)))
        ]
        for job in jobs:
            job.result()
    print("done", flush=True)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        pretrain("J03WQQ", GPUS[0], epochs=2, max_windows=8000)
    else:
        main()
