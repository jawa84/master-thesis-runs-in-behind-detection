"""Tests the engineered features for duplicates before model training; uses no labels.

Usage (environment ``xgboost``):
    python src_features/test_duplicates.py
"""

import itertools
import os
import re

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

FEATURE_FILE = REPO_ROOT + "/data/results/features/merged/coverIoU_runData_allMatches_allFeatures_matchHalfsShorten.csv"
CANDIDATES_FILE = REPO_ROOT + "/src_rule_based/klemp_et_al/coverIoU/runs_behind_klemp_merged_influence.csv"
RULE_FILES = [
    REPO_ROOT + "/src_rule_based/klemp_et_al/rules_lowestfn.py",
    REPO_ROOT + "/src_rule_based/klemp_et_al/rules_highestprec.py",
]
OUT_DIR = REPO_ROOT + "/data/results/features/duplicates"

# Not features: identifiers, time keys and labels.
ID_COLS = [
    "runId",
    "match_id",
    "half",
    "team_ha",
    "team",
    "player",
    "jID",
    "xID",
    "start_frame",
    "end_frame",
    "start_timecode",
    "end_timecode",
]
LABEL_COLS = ["is_gt", "gt_ignore", "gt_ann"]
# Features excluded from the models for a reason other than duplication.
EXCLUDED_OTHER = {
    "x_start": "raw pitch coordinate, sign depends on the playing direction",
    "y_start": "raw pitch coordinate, sign depends on the playing direction",
    "x_end": "raw pitch coordinate, sign depends on the playing direction",
    "y_end": "raw pitch coordinate, sign depends on the playing direction",
    "attack_sign": "playing direction of the half (helper for the coordinates), not a property of the run",
    "possession_team_start": "team in possession (home / away), not relative to the runner",
}

# Columns dropped from the model input (xgboost_classifier.DROP_COLS); only for the column in_current_models.
CURRENT_MODEL_DROP = {
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "attack_sign",
    "possession_team_start",
    "power_distance_ratio",
    "ball_alive_start",
    "poss_any_run",
}
REMOVE_DERIVED = False  # remove only true duplicates and constants; derived features are reported


def _fold(angle):
    return np.where(angle > 90, 180 - angle, angle)


# Transforms from the feature code (features_dist.py, features_shape.py), each verified on all segments.
# derived feature: (determining feature, function A -> expected B, tolerance, code reference)
FORMULAS = {
    "steepness_angle_deg": (
        "run_angle_attack_deg",
        lambda a: np.abs(a),
        1e-6,
        "features_dist.py: atan2(|dy|, dx) = |run angle|",
    ),
    "shape_angle_deg": (
        "run_angle_attack_deg",
        lambda a: _fold(np.abs(a)),
        0.01,
        "features_shape.py: atan2(|dy|, |dx|) = run angle folded to 0-90 deg; NaN for segments "
        "too short for the shape fit",
    ),
    "steepness": (
        "run_angle_attack_deg",
        lambda a: np.where(np.abs(a) < 90, np.tan(np.radians(np.abs(a))), np.nan),
        None,
        "features_dist.py: |dy| / dx for forward runs = tan(|run angle|); NaN for backward runs",
    ),
}

TOL = 1e-9
LOW_CARD = 50  # bijective and categorical tests only for features with at most this many values
NEAR = 0.95


def load():
    """Reads the features (labels dropped), the candidate mask and the features used in the rules."""
    df = pd.read_csv(FEATURE_FILE, low_memory=False)
    features = [c for c in df.columns if c not in ID_COLS + LABEL_COLS]
    candidates = set(pd.read_csv(CANDIDATES_FILE, usecols=["runId"]).runId)
    in_cand = df.runId.isin(candidates).to_numpy()
    rule_text = "\n".join(open(f).read() for f in RULE_FILES)
    rule_feats = {f for f in features if re.search(r"\b" + re.escape(f) + r"\b", rule_text)}
    return df[features], in_cand, rule_feats


def kind(values):
    if values.dtype == bool or set(pd.unique(values.dropna())) <= {0, 1, True, False}:
        return "boolean"
    return "numeric" if pd.api.types.is_numeric_dtype(values) else "categorical"


def codes(values):
    return pd.factorize(values.astype(object).where(values.notna(), "__nan__"))[0]


def feature_group(name):
    """Kind of information of a feature (same grouping as tabpfn_importance.feature_group)."""
    rules = [
        ("defensive line", ("line_", "crossed_line", "beyond_line", "n_opp_ahead", "n_opp_passed")),
        ("opponent reaction", ("nearest_opp_", "_opp_delta_v", "opp_retreat", "n_opp_retreating")),
        ("possession", ("possession", "poss_")),
        ("ball status", ("ball_alive", "alive_frac")),
        ("ball / runner relation", ("ball_distance", "ball_near", "ball_x_rel", "A_dist_runner_ball", "A_runner_")),
        ("goal distance", ("goal_distance", "goalLine")),
        (
            "players around (density)",
            (
                "nearest_opponent",
                "opponents_within",
                "teammates_within",
                "all_players",
                "weighted_opponent",
                "local_density",
                "distance_weighted",
                "opponent_distance",
            ),
        ),
        ("acceleration", ("accel",)),
        ("metabolic power", ("metaPower",)),
        ("speed", ("vel", "speed_category")),
        ("direction / shape", ("angle", "lateral", "longitudinal", "steepness", "run_shape", "linearity")),
        ("length (duration, distance)", ("duration_s", "distance_m")),
        ("pitch zone / position", ("position", "zone_", "third_", "lane_")),
    ]
    for group, keys in rules:
        if any(k in name for k in keys):
            return group
    return "other"


def inventory(X, in_cand, rule_feats):
    """One row per feature: group, type, number of values, missing share, constant flags, use in the rules."""
    rows = []
    for column in X.columns:
        values = X[column]
        rows.append(
            dict(
                feature=column,
                group=feature_group(column),
                kind=kind(values),
                n_values=int(values.nunique(dropna=True)),
                missing_share=round(float(values.isna().mean()), 4),
                constant_all=values.nunique(dropna=False) <= 1,
                constant_candidates=values[in_cand].nunique(dropna=False) <= 1,
                used_in_rules=column in rule_feats,
            )
        )
    return pd.DataFrame(rows)


def numeric_pairs(X, cols):
    """Identical / affine / monotone pairs among numeric features, and near duplicates."""
    num = X[cols].astype(float)
    nan = num.isna().to_numpy()
    rank = num.rank()  # screening; the exact check on the rows where both are defined follows
    rho = rank.corr().to_numpy()
    dup, near = [], []
    for i, j in zip(*np.triu_indices(len(cols), 1)):
        if not np.isfinite(rho[i, j]) or abs(rho[i, j]) < NEAR:
            continue
        a, b = cols[i], cols[j]
        both = ~nan[:, i] & ~nan[:, j]
        x, y = num[a].to_numpy()[both], num[b].to_numpy()[both]
        same_missing = bool((nan[:, i] == nan[:, j]).all())
        spearman = pd.Series(x).rank().corr(pd.Series(y).rank())
        pearson = np.corrcoef(x, y)[0, 1]
        if np.allclose(x, y, rtol=TOL, atol=TOL):
            relation = "identical"
        elif abs(pearson) >= 1 - TOL:
            relation = "affine"
        elif abs(spearman) >= 1 - TOL:
            relation = "monotone"
        else:
            relation = None
        row = dict(
            feature_a=a,
            feature_b=b,
            spearman=round(spearman, 6),
            pearson=round(pearson, 6),
            rows_both_defined=int(both.sum()),
            same_missing=same_missing,
        )
        if relation and same_missing:
            dup.append(dict(row, relation=relation))
        else:
            near.append(dict(row, note=f"{relation} where both defined, missing rows differ" if relation else ""))
    return dup, near


def low_card_pairs(X, cols):
    """Bijective pairs (true duplicates) and one-way relations among low-cardinality features."""
    code = {c: codes(X[c]) for c in cols}
    dup, derivable = [], []
    for a, b in itertools.combinations(cols, 2):
        joint = pd.DataFrame({"a": code[a], "b": code[b]}).drop_duplicates()
        a_det_b = joint.groupby("a").b.nunique().max() == 1  # b is a function of a
        b_det_a = joint.groupby("b").a.nunique().max() == 1
        if a_det_b and b_det_a:
            dup.append(dict(feature_a=a, feature_b=b, relation="bijective", same_missing=True))
        elif a_det_b:
            derivable.append(dict(determines=a, derived=b, relation="categorical"))
        elif b_det_a:
            derivable.append(dict(determines=b, derived=a, relation="categorical"))
    return dup, derivable


def step_pairs(X, numeric_many, low_card):
    """Low-cardinality B that is a step function (thresholds / bins) of one numeric A."""
    out = []
    for a in numeric_many:
        A = X[a].to_numpy(dtype=float)
        order = np.argsort(A, kind="stable")
        As = A[order]
        nan_a = np.isnan(As)
        for b in low_card:
            if b == a:
                continue
            B = X[b].astype(object).where(X[b].notna(), "__nan__").to_numpy()[order]
            if len(set(B[nan_a])) > 1:
                continue
            Av, Bv = As[~nan_a], B[~nan_a]
            tie = Av[1:] == Av[:-1]
            if (Bv[1:][tie] != Bv[:-1][tie]).any():
                continue
            changes = int((Bv[1:] != Bv[:-1]).sum())
            if changes <= len(set(Bv)) - 1:
                out.append(
                    dict(determines=a, derived=b, relation="step function", check=f"{changes} threshold(s) on {a}")
                )
    return out


def formula_pairs(X):
    """Verifies the FORMULAS on all segments; a formula counts only if it holds wherever B is defined."""
    out = []
    for b, (a, transform, tol, ref) in FORMULAS.items():
        expected = transform(X[a].to_numpy(dtype=float))
        actual = X[b].to_numpy(dtype=float)
        both = ~np.isnan(expected) & ~np.isnan(actual)
        if b == "steepness":  # compared as angles: tan amplifies the rounding of the stored angle near 90 deg
            diff = np.abs(np.degrees(np.arctan(actual[both])) - np.degrees(np.arctan(expected[both])))
            tol = 0.05
        else:
            diff = np.abs(actual[both] - expected[both])
        extra_nan = int((np.isnan(actual) & ~np.isnan(expected)).sum())
        extra = ~np.isnan(actual) & np.isnan(expected)
        extra_val = int(extra.sum())
        # B may be defined where A is NaN only for segments without displacement: there A has no direction and
        # B is an artefact of atan2(+-0, +-0), so B carries no information either.
        zero = ((X["longitudinal_displacement_m"] == 0) & (X["lateral_displacement_m"] == 0)).to_numpy()
        holds = bool(diff.max() <= tol) and extra_nan == 0 and bool(zero[extra].all())
        out.append(
            dict(
                determines=a,
                derived=b,
                relation="formula" if holds else "formula FAILED",
                check=f"max diff {diff.max():.4g} (tol {tol}); B NaN where formula defined: {extra_nan}; "
                f"B defined where formula NaN: {extra_val} (all zero displacement: {bool(zero[extra].all())}); {ref}",
            )
        )
    return out


def decide(inv, dup_pairs, derived, features):
    """Joins duplicate pairs into groups and keeps one feature per group (rule features first, then table order)."""
    parent = {f: f for f in features}

    def root(f):
        while parent[f] != f:
            f = parent[f]
        return f

    for _, pair in dup_pairs.iterrows():
        parent[root(pair.feature_b)] = root(pair.feature_a)
    order = {f: i for i, f in enumerate(features)}
    rule = dict(zip(inv.feature, inv.used_in_rules))
    groups = {}
    for f in features:
        groups.setdefault(root(f), []).append(f)
    keeper = {}
    for members in groups.values():
        kept_feature = sorted(members, key=lambda f: (not rule[f], order[f]))[0]
        for f in members:
            keeper[f] = kept_feature

    rel = {}
    for _, pair in dup_pairs.iterrows():
        rel[(pair.feature_a, pair.feature_b)] = rel[(pair.feature_b, pair.feature_a)] = pair.relation
    derived_of = {}
    for _, relation in derived[derived.relation.isin(["categorical", "step function", "formula"])].iterrows():
        derived_of.setdefault(relation.derived, []).append(relation.determines)
    rows = []
    for _, feature_row in inv.iterrows():
        f = feature_row.feature
        sources = [a for a in derived_of.get(f, []) if keeper.get(a) == a and a not in EXCLUDED_OTHER]
        if f in EXCLUDED_OTHER:
            status, reason, duplicate_of = "excluded", EXCLUDED_OTHER[f], ""
        elif feature_row.constant_all:
            status, reason, duplicate_of = "removed", "constant on all segments", ""
        elif keeper[f] != f:
            status, duplicate_of = "removed", keeper[f]
            reason = f"true duplicate ({rel.get((f, keeper[f]), 'same group')})"
        elif feature_row.constant_candidates:
            status, reason, duplicate_of = "removed", "constant within the ML candidates (fixed by the pre-filter)", ""
        elif REMOVE_DERIVED and sources:
            status, reason, duplicate_of = "removed", "derived: deterministic function of " + sources[0], sources[0]
        else:
            status, reason, duplicate_of = "kept", "", ""
            dups = [m for m in features if keeper[m] == f and m != f]
            if dups:
                reason = "kept for its duplicate group: " + ", ".join(dups)
            if sources:
                reason = (reason + "; " if reason else "") + "derived from " + ", ".join(sources) + " (kept)"
        rows.append(
            dict(
                feature=f,
                status=status,
                reason=reason,
                duplicate_of=duplicate_of,
                used_in_rules=feature_row.used_in_rules,
                in_current_models=f not in CURRENT_MODEL_DROP,
            )
        )
    return pd.DataFrame(rows)


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    X, in_cand, rule_feats = load()
    features = list(X.columns)
    inv = inventory(X, in_cand, rule_feats)
    kinds = dict(zip(inv.feature, inv.kind))
    numeric = [
        f for f in features if kinds[f] in ("numeric", "boolean") and not inv.set_index("feature").constant_all[f]
    ]
    low_card = [
        f
        for f in features
        if inv.set_index("feature").n_values[f] <= LOW_CARD and not inv.set_index("feature").constant_all[f]
    ]

    dup_num, near = numeric_pairs(X, numeric)
    dup_cat, derivable = low_card_pairs(X, low_card)
    numeric_many = [f for f in numeric if inv.set_index("feature").n_values[f] > LOW_CARD]
    derivable += step_pairs(X, numeric_many, low_card) + formula_pairs(X)
    seen = {(d["feature_a"], d["feature_b"]) for d in dup_num}
    dup_cat = [d for d in dup_cat if (d["feature_a"], d["feature_b"]) not in seen]
    dup_pairs = pd.DataFrame(
        dup_num + dup_cat,
        columns=["feature_a", "feature_b", "relation", "spearman", "pearson", "rows_both_defined", "same_missing"],
    )
    near = pd.DataFrame(near).sort_values("spearman", key=abs, ascending=False) if near else pd.DataFrame()
    derivable = pd.DataFrame(derivable, columns=["determines", "derived", "relation", "check"])
    decision = decide(inv, dup_pairs, derivable, features)

    inv.to_csv(os.path.join(OUT_DIR, "feature_inventory.csv"), index=False)
    dup_pairs.to_csv(os.path.join(OUT_DIR, "duplicate_pairs.csv"), index=False)
    near.to_csv(os.path.join(OUT_DIR, "near_duplicates.csv"), index=False)
    derivable.to_csv(os.path.join(OUT_DIR, "derived.csv"), index=False)
    decision.to_csv(os.path.join(OUT_DIR, "feature_decision.csv"), index=False)
    kept = decision[decision.status == "kept"].feature.tolist()
    with open(os.path.join(OUT_DIR, "model_features.txt"), "w") as fh:
        fh.write("\n".join(kept) + "\n")

    counts = decision.status.value_counts().to_dict()
    report = [
        "# Feature duplicate test",
        "",
        f"Population: {len(X):,} segments (all evaluated halves), {int(in_cand.sum()):,} of them ML candidates. "
        f"Original features: {len(features)}. Kept: {counts.get('kept', 0)}, removed: {counts.get('removed', 0)}, "
        f"excluded for another reason: {counts.get('excluded', 0)}. REMOVE_DERIVED = {REMOVE_DERIVED}.",
        "",
        "## True duplicate pairs",
        "",
        md_table(dup_pairs.drop(columns=["same_missing"])),
        "",
        "## Table 1: all original features",
        "",
        md_table(inv),
        "",
        "## Table 2: kept / removed",
        "",
        md_table(decision),
        "",
        f"## Near duplicates (|Spearman| >= {NEAR}, not removed)",
        "",
        md_table(near) if len(near) else "none",
        "",
        f"## Derived features (one-way; removed: {REMOVE_DERIVED})",
        "",
        md_table(derivable) if len(derivable) else "none",
        "",
    ]
    with open(os.path.join(OUT_DIR, "report.md"), "w") as fh:
        fh.write("\n".join(report))
    print("\n".join(report[:4]))
    print(dup_pairs.to_string(index=False))


if __name__ == "__main__":
    main()
