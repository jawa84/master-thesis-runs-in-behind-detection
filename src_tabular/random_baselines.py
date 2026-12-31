"""Random baselines for the three research questions, run level.

Usage (environment ``xgboost``), after ``highestprec_search.py 0.84``:
    RIB_GT_MATCHING=coverIoU RIB_STAGE2_OUTPUT_DIR=<model output dir> python random_baselines.py
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = Path(__file__).resolve().parent
ROOT = Path(REPO_ROOT)
sys.path.insert(0, str(ROOT / "src_rule_based/klemp_et_al"))
sys.path.insert(0, str(ROOT / "src_rule_based/klemp_et_al/analysis"))

_spec = importlib.util.spec_from_file_location("compare", HERE / "compare_models.py")
compare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare)
stage2 = compare.stage2
import highestprec_search  # builds the table of the pre-filter output on import
import rules_eval
import run_level

N_DRAWS = 30
SEED = 0
MIN_IOUS = [0.0, 0.3, 0.5]
FINAL_MODELS = ["tabpfn", "gnn_all_pre_tuned"]
OP_TARGETS = {"recall80": 0.80, "recall90": 0.90, "recall95": 0.95}
HP_HELDOUT_JSON = ROOT / "data/results/rules/analysis/highestprec_search_floor0.84.json"
HP_INSAMPLE_FILE = ROOT / "data/results/rules/highestPrec/coverIoU/runs_behind_klemp_highestPrec.csv"
OUT_DIR = ROOT / "data/results/baselines"
SEG_COLS = ["runId", "position", "ball_alive_start", "speed_category", "start_frame", "end_frame"] + run_level.KEY


def metrics(kept, ann, min_iou, gap=run_level.GAP_FRAMES):
    """Run-level metrics of the kept segments."""
    r = run_level.evaluate(kept.assign(score=1.0), ann, gap=gap, min_iou=min_iou)
    p, rec = r["precision"], r["recall"]
    return dict(
        events=r["events"],
        tp=r["tp"],
        fp=r["fp"],
        fn=r["annotations"] - r["tp"],
        precision=p,
        recall=rec,
        f1=2 * p * rec / (p + rec) if p + rec else 0.0,
    )


def scopes(kept, ann, matches):
    """('pooled', kept, all annotations) and one entry per match."""
    yield "pooled", kept, ann
    for m in matches:
        yield m, kept[kept.match_id == m], ann[ann.match_id == m]


def main():
    """Evaluates every method and its random baselines and writes the tables and the summary."""
    rng = np.random.default_rng(SEED)
    ann = run_level.load_annotations()
    seg = rules_eval.load_runs("coverIoU")[SEG_COLS].reset_index(drop=True)
    matches = sorted(seg.match_id.unique())
    meta_cols = ["runId", "is_gt", "start_frame", "end_frame"] + run_level.KEY + ["gt_ignore", "gt_ann"]
    meta = pd.read_csv(stage2.CANDIDATES_FILE, usecols=meta_cols, dtype={"gt_ann": str})

    pools = {
        "all": np.ones(len(seg), bool),
        "moving": (
            (seg.position != "TW") & (seg.ball_alive_start == 1) & seg.speed_category.isin({"running", "sprinting"})
        ).to_numpy(),
        "candidates": seg.runId.isin(meta.runId).to_numpy(),
    }
    print(
        {k: int(v.sum()) for k, v in pools.items()},
        "| candidates inside moving pool:",
        int((pools["candidates"] & pools["moving"]).sum()),
    )
    pool_idx = {
        (p, m): np.flatnonzero(mask & (seg.match_id == m).to_numpy()) for p, mask in pools.items() for m in matches
    }

    # Kept segments of every method.
    methods = {}  # name -> (research question, evaluation, kept runIds, pools)
    methods["pre-filter rules"] = ("RQ1", "in-sample", set(meta.runId), ["all", "moving"])

    hp_in = pd.read_csv(HP_INSAMPLE_FILE, usecols=["runId"])
    methods["standalone rules"] = ("RQ2", "in-sample", set(hp_in.runId), ["all", "moving"])
    with open(HP_HELDOUT_JSON) as file:
        folds = json.load(file)["folds"]
    held = set()
    base = highestprec_search.BASE
    for m in matches:
        test = base[base.match_id == m].reset_index(drop=True)
        names = [n for n, _ in folds[m]["definition"]] + [n for n, _ in folds[m]["rib"]]
        kept = test[highestprec_search.apply(test, names)]
        held |= set(kept.runId)
        check = rules_eval.run_metrics(kept, ann[ann.match_id == m])
        assert check["kept"] == folds[m]["heldout"]["kept"], (m, check["kept"], folds[m]["heldout"]["kept"])
    methods["standalone rules (held-out)"] = ("RQ2", "held-out", held, ["all", "moving"])

    preds = {n: pd.read_csv(Path(compare.OUTPUT_DIR) / f"{n}_predictions.csv") for n in FINAL_MODELS}
    keys = ["outer_match", "split", "runId"]
    norm = {n: compare.percentile_scores(p).set_index(keys) for n, p in preds.items()}
    ens = norm[FINAL_MODELS[0]][["match_id", "is_gt"]].copy()
    ens["proba"] = np.mean([norm[n]["proba"].reindex(ens.index) for n in FINAL_MODELS], axis=0)
    ens = compare.with_labels(ens.reset_index(), meta)
    res, _, kept_f1 = compare.apply_inner_f1_thresholds(ens, meta, ann)
    print(
        f"final ensemble @ f1: P {res['precision']:.3f} R {res['recall']:.3f} F1 {res['f1']:.3f} events {res['events']}"
    )
    methods["final ensemble @ f1"] = (
        "RQ3",
        "held-out",
        set(pd.concat(kept_f1.values()).runId),
        ["candidates", "moving", "all"],
    )
    for op, target in OP_TARGETS.items():
        kept = []
        for _, fold in ens.groupby("outer_match"):
            t = stage2.threshold_for_recall_df(fold[fold.split == "inner"], target)
            test = fold[fold.split == "outer"]
            kept.append(test[test.proba >= t])
        methods[f"final ensemble @ {op}"] = (
            "RQ3",
            "held-out",
            set(pd.concat(kept).runId),
            ["candidates", "moving", "all"],
        )

    # Method vs. random.
    rows = []
    for name, (rq, evaluation, ids, method_pools) in methods.items():
        kept = seg[seg.runId.isin(ids)]
        k = kept.groupby("match_id").size().reindex(matches, fill_value=0)
        base = dict(rq=rq, method=name, evaluation=evaluation, segments=len(kept))
        for iou in MIN_IOUS:
            for scope, kk, aa in scopes(kept, ann, matches):
                rows.append(
                    dict(base, selector="method", pool="", min_iou=iou, scope=scope, draws=1, **metrics(kk, aa, iou))
                )
        for pool in method_pools:
            draws = {(iou, s): [] for iou in MIN_IOUS for s in ["pooled"] + matches}
            for _ in range(N_DRAWS):
                pick = np.concatenate([rng.choice(pool_idx[(pool, m)], size=int(k[m]), replace=False) for m in matches])
                rnd = seg.iloc[pick]
                for iou in MIN_IOUS:
                    for scope, kk, aa in scopes(rnd, ann, matches):
                        draws[(iou, scope)].append(metrics(kk, aa, iou))
            for (iou, scope), d in draws.items():
                d = pd.DataFrame(d)
                row = dict(
                    base, selector="random", pool=pool, min_iou=iou, scope=scope, draws=N_DRAWS, **d.mean().to_dict()
                )
                row.update({f"{c}_sd": d[c].std() for c in ("precision", "recall", "f1", "events", "tp")})
                rows.append(row)
        print(f"done: {name}")

    # Trivial references.
    everything = metrics(seg, ann, 0.0, gap=None)
    rows.append(
        dict(
            rq="RQ1",
            method="review everything (no merge)",
            evaluation="-",
            segments=len(seg),
            selector="trivial",
            pool="all",
            min_iou=0.0,
            scope="pooled",
            draws=1,
            **everything,
        )
    )
    rows.append(
        dict(
            rq="all",
            method="predict nothing",
            evaluation="-",
            segments=0,
            selector="trivial",
            pool="",
            min_iou=0.0,
            scope="pooled",
            draws=1,
            events=0,
            tp=0,
            fp=0,
            fn=len(ann),
            precision=np.nan,
            recall=0.0,
            f1=0.0,
        )
    )

    # Average precision on the held-out candidates (segment level).
    outer = ens[(ens.split == "outer") & stage2.label_mask(ens)]
    ap_model = average_precision_score(outer.is_gt, outer.proba)
    ap_rand = [average_precision_score(outer.is_gt, rng.random(len(outer))) for _ in range(N_DRAWS)]
    ap_rows = [
        dict(
            rq="RQ3",
            method="final ensemble",
            segments=len(outer),
            positives=int(outer.is_gt.sum()),
            prevalence=outer.is_gt.mean(),
            ap_model=ap_model,
            ap_random=np.mean(ap_rand),
            ap_random_sd=np.std(ap_rand, ddof=1),
        )
    ]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "random_baselines.csv", index=False)
    pd.DataFrame(ap_rows).to_csv(OUT_DIR / "random_baselines_ap.csv", index=False)

    # Summary: pooled, any overlap.
    lines = [
        f"Random baselines, run level, GT {len(ann)} annotations, {N_DRAWS} draws stratified by match, seed {SEED}.",
        "Pools (segments): " + ", ".join(f"{k} {int(v.sum())}" for k, v in pools.items()),
        "",
    ]
    main_rows = table[(table.scope == "pooled") & (table.min_iou == 0.0)]
    for name in methods:
        part = main_rows[main_rows.method == name]
        meth = part[part.selector == "method"].iloc[0]
        lines.append(
            f"{methods[name][0]} {name} [{methods[name][1]}], {int(meth.segments)} segments: "
            f"events {int(meth.events)}, found {int(meth.tp)}/{len(ann)}, "
            f"P {meth.precision:.3f} R {meth.recall:.3f} F1 {meth.f1:.3f}"
        )
        for _, r in part[part.selector == "random"].iterrows():
            lines.append(
                f"    random ({r.pool:10s}): events {r.events:7.1f}, found {r.tp:6.1f} +- {r.tp_sd:4.1f}, "
                f"P {r.precision:.3f} R {r.recall:.3f} +- {r.recall_sd:.3f} F1 {r.f1:.3f} +- {r.f1_sd:.3f}"
                f"  | lift F1 {meth.f1 / r.f1 if r.f1 else float('nan'):.1f}x"
            )
    lines += [
        "",
        f"review everything (all segments, no merge): recall {everything['recall']:.3f} "
        f"({everything['tp']}/{len(ann)} annotations have a segment), {len(seg)} segments",
        "predict nothing: recall 0, F1 0",
        f"AP on held-out candidates (segment level): final ensemble {ap_model:.3f}, random "
        f"{np.mean(ap_rand):.3f} +- {np.std(ap_rand, ddof=1):.3f}, prevalence {outer.is_gt.mean():.3f}",
    ]
    text = "\n".join(lines)
    print("\n" + text)
    (OUT_DIR / "random_baselines.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
