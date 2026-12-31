"""Density features vs. the labels: correlation, AUC, leave-one-match-out thresholds and their run-level effect.

Usage (environment ``xgboost``):
    python density_analysis.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import rules_eval
import run_level

MATCHING = "coverIoU"
NAMES = [
    "opponents_within_5m",
    "opponents_within_10m",
    "teammates_within_10m",
    "mean_opponent_distance_within_10m_m",
    "opponents_within_15m",
    "weighted_opponent_proximity",
    "local_density_within_10m",
    "distance_weighted_opponent_count_10m",
]
BASE = [
    "runId",
    "match_id",
    "half",
    "team_ha",
    "jID",
    "start_frame",
    "end_frame",
    "is_gt",
    "gt_ignore",
    "gt_ann",
    "position",
    "ball_alive_start",
]
CANDIDATES = f"{REPO_ROOT}/src_rule_based/klemp_et_al/{MATCHING}/runs_behind_klemp_merged_influence.csv"
OUT = f"{REPO_ROOT}/data/results/rules/analysis/density_"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
KEEPS = (0.98, 0.95)  # share of annotated training segments a threshold keeps


def add_features(df):
    """Adds the change (end - start) of every density feature; returns the table and all feature columns."""
    feats = []
    for n in NAMES:
        df[f"delta_{n}"] = df[f"end_{n}"] - df[f"start_{n}"]
        feats += [f"start_{n}", f"end_{n}", f"delta_{n}"]
    return df, feats


def analyze(df, feats):
    """Segment-level statistics of each feature, with leave-one-match-out thresholds."""
    df = df[rules_eval.label_mask(df)].reset_index(drop=True)  # ignored fragments count in neither class
    y = df["is_gt"].to_numpy()
    rows = []
    for col in feats:
        values = df[col].astype(float)
        known = values.notna().to_numpy()
        r_pb = pointbiserialr(y[known], values[known])[0]
        rho = spearmanr(y[known], values[known])[0]
        auc = roc_auc_score(y[known], values[known])
        sign = 1 if auc >= 0.5 else -1  # +1: annotated segments have higher values, rule ">="
        row = dict(
            feature=col,
            nan_share=round(1 - known.mean(), 3),
            r_pointbiserial=r_pb,
            spearman=rho,
            auc=max(auc, 1 - auc),
            rule=">=" if sign > 0 else "<=",
            gt_median=np.nanmedian(values[y == 1]),
            nongt_median=np.nanmedian(values[y == 0]),
        )
        for keep in KEEPS:
            thr = sign * np.nanquantile(sign * values[y == 1], 1 - keep)  # on all matches, for reporting
            rec, rem = [], []
            for match in df["match_id"].unique():
                test = (df["match_id"] == match).to_numpy()
                t = np.nanquantile(sign * values[~test & (y == 1)], 1 - keep)
                kept = (sign * values[test] >= t) | values[test].isna()
                rec.append(kept[y[test] == 1].mean())
                rem.append(1 - kept[y[test] == 0].mean())
            k = int(keep * 100)
            row.update({f"thr{k}": thr, f"lomo_seg_recall{k}": np.mean(rec), f"lomo_fp_removed{k}": np.mean(rem)})
        rows.append(row)
    return pd.DataFrame(rows)


def run_level_effect(cands, feats_sel, annotations, keep):
    """Run-level effect of each threshold rule, leave-one-match-out.

    The threshold comes from the annotated segments of the other matches and is applied to all segments of the
    held-out match, the ignored fragments included.
    """
    base = run_level.evaluate(cands.assign(score=1.0), annotations)
    counted = rules_eval.label_mask(cands)
    rows = [
        dict(
            feature="(none)",
            rule="",
            thr_range="",
            events=base["events"],
            tp=base["tp"],
            fp=base["fp"],
            fn=base["annotations"] - base["tp"],
            precision=base["precision"],
        )
    ]
    for col, sign in feats_sel:
        values = cands[col].astype(float)
        kept_all, thrs = [], []
        for match in cands["match_id"].unique():
            test = (cands["match_id"] == match).to_numpy()
            train_gt = ~test & counted & (cands["is_gt"] == 1).to_numpy()
            t = np.nanquantile(sign * values[train_gt], 1 - keep)
            thrs.append(sign * t)
            kept_all.append(cands[test & (((sign * values) >= t) | values.isna()).to_numpy()])
        result = run_level.evaluate(pd.concat(kept_all).assign(score=1.0), annotations)
        rows.append(
            dict(
                feature=col,
                rule=">=" if sign > 0 else "<=",
                thr_range=f"{min(thrs):.3g}..{max(thrs):.3g}",
                events=result["events"],
                tp=result["tp"],
                fp=result["fp"],
                fn=result["annotations"] - result["tp"],
                precision=result["precision"],
            )
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    annotations = run_level.load_annotations()
    dens_cols = [f"{p}_{n}" for n in NAMES for p in ("start", "end")]
    full = pd.read_csv(rules_eval.eval_file(MATCHING), usecols=BASE + dens_cols, dtype={"gt_ann": str})
    full = full[(full["position"] != "TW") & (full["ball_alive_start"] == 1)].copy()
    full, feats = add_features(full)
    cands = pd.read_csv(CANDIDATES, usecols=BASE + dens_cols, dtype={"gt_ann": str})
    cands, _ = add_features(cands)

    for label, df in (("A_noGK_ballAlive", full), ("B_lowestFN_candidates", cands)):
        res = analyze(df, feats).sort_values("auc", ascending=False).round(3)
        res.to_csv(f"{OUT}{label}.csv", index=False)
        n_positive = int(df.is_gt[rules_eval.label_mask(df)].sum())
        print(f"\n===== {label}: {len(df)} segments, {n_positive} positive (coverIoU)")
        print(res.to_string(index=False))

    res_b = pd.read_csv(f"{OUT}B_lowestFN_candidates.csv")
    sel = [(f, 1 if r == ">=" else -1) for f, r in zip(res_b.feature, res_b.rule)]
    for keep in KEEPS:
        eff = run_level_effect(cands, sel, annotations, keep).round(3)
        eff.to_csv(f"{OUT}run_level_keep{int(keep * 100)}.csv", index=False)
        print(f"\n===== run level on lowestFN candidates, LOMO threshold keeping {keep:.0%} of training GT segments")
        print(eff.sort_values(["fn", "fp"]).to_string(index=False))
