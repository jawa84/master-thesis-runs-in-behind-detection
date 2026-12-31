"""Run-level search of the standalone rules (highestPrec) with leave-one-match-out.

Usage (environment ``xgboost``):
    python highestprec_search.py [recall floor, default 0.80]
    SITUATIONAL=1 also offers distance-dependent speed and length rules as definition criteria.
    OUT_SUFFIX is appended to the name of the output file.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
import rules_eval
import rules_lowestfn
import run_level

RECALL_FLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.80
MIN_GAIN = 0.005
MAX_STEPS = 6
SITUATIONAL = os.environ.get("SITUATIONAL", "0") == "1"
OUT = (
    REPO_ROOT
    + "/data/results/rules/analysis/highestprec_search"
    + os.environ.get("OUT_SUFFIX", "")
    + ("_situational" if SITUATIONAL else "")
)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
QS = np.arange(0.1, 0.91, 0.1)


def load_base():
    """Segments kept by the pre-filter, with helper columns and boolean columns parsed."""
    df = rules_eval.load_runs("coverIoU")
    for _, rule in rules_lowestfn.RULES:
        df = rule(df)
    df = df.reset_index(drop=True)
    df["abs_angle"] = df["run_angle_attack_deg"].abs()
    df["abs_y_end"] = df["y_end"].abs()
    for c in [
        "crossed_line",
        "beyond_line_end",
        "runner_team_in_possession_start",
        "runner_team_in_possession_start_hyb",
        "A_runner_carrier_start",
        "A_runner_carrier_start_hyb",
    ]:
        df[c] = df[c].astype(str).str.lower().eq("true")
    return df


def at_least(col, t):
    return lambda d: d[col] >= t


def at_most(col, t):
    return lambda d: d[col] <= t


def below(col, t):
    return lambda d: d[col] < t


def quantiles(df, col):
    """Deciles of a column (10 % to 90 %), rounded, as candidate thresholds."""
    return sorted({round(float(v), 3) for v in np.nanquantile(df[col].astype(float), QS)})


def influence(k, a, b):
    """Influence rule: overcome at least k opponents or the line, or the line / nearest opponent retreats."""

    def rule(d):
        overcome = (d["n_opp_passed"] >= k) | d["crossed_line"] | d["beyond_line_end"]
        influenced = (d["line_retreat_m"] >= a) | (d["nearest_opp_retreat_delta_mps"] >= b)
        return overcome | influenced

    return rule


def dynamic(fv, fg, sv, sg):
    """Speed rule: fast branch (peak speed fv, line gap fg) or slow branch (peak speed sv, line gap sg)."""

    def rule(d):
        fast = (d["peak_velocity"] >= fv) & (d["line_gap_min_m"] <= fg)
        slow = (d["peak_velocity"] >= sv) & (d["line_gap_min_m"] <= sg)
        return fast | slow

    return rule


def candidates(df):
    """All candidate rules of both groups as lists of (name, function)."""
    D, R = [], []
    # Definition
    for t in (0.3, 0.5, 0.7, 0.9):
        D += [
            (f"possession: poss_frac_run >= {t}", at_least("poss_frac_run", t)),
            (f"possession: poss_frac_run_hyb >= {t}", at_least("poss_frac_run_hyb", t)),
        ]
    D += [
        ("possession: team in possession at start", lambda d: d["runner_team_in_possession_start"]),
        ("possession: team in possession at start (hyb)", lambda d: d["runner_team_in_possession_start_hyb"]),
    ]
    for t in (0.9, 0.7, 0.5, 0.3, 0.1):
        D += [
            (f"ball control: ball_near_frac_run < {t}", below("ball_near_frac_run", t)),
            (f"ball control: A_runner_nearest_frac_win < {t}", below("A_runner_nearest_frac_win", t)),
        ]
    D += [
        ("ball control: not carrier at start", lambda d: ~d["A_runner_carrier_start"]),
        ("ball control: not carrier at start (hyb)", lambda d: ~d["A_runner_carrier_start_hyb"]),
    ]
    for t in (80, 75, 70, 65, 60, 55, 50, 45):
        D.append((f"direction: |run_angle_attack_deg| <= {t}", at_most("abs_angle", t)))
    D += [
        (f"direction: movement_to_goal_angle_deg <= {t}", at_most("movement_to_goal_angle_deg", t))
        for t in quantiles(df, "movement_to_goal_angle_deg")[4:]
    ]
    D += [
        (f"direction: longitudinal_displacement_m >= {t}", at_least("longitudinal_displacement_m", t))
        for t in quantiles(df, "longitudinal_displacement_m")[:5]
    ]
    D += [(f"distance: distance_m >= {t}", at_least("distance_m", t)) for t in (3, 4, 5, 6, 8, 10)]
    for t in range(19, 26):
        D.append((f"dynamic: peak_velocity >= {t}", at_least("peak_velocity", t)))
    for col in ("avg_velocity", "abs_vel_increase", "peak_accel", "peak_metaPowerWkg"):
        D += [(f"dynamic: {col} >= {t}", at_least(col, t)) for t in quantiles(df, col)[:6]]
    # Close to the last defender a short dynamic movement suffices, further away it does not.
    for fv in (19, 20, 21, 22, 23):
        for fg in (30, 25, 20, 15, 10):
            for sv in (15, 16, 17, 18, 19):
                for sg in (4, 3, 2, 1):
                    if (fv, fg, sv, sg) != (19, 30, 15, 4):
                        D.append(
                            (
                                f"dynamic: fast peak_velocity >= {fv} & line_gap_min_m <= {fg} "
                                f"| slow peak_velocity >= {sv} & line_gap_min_m <= {sg}",
                                dynamic(fv, fg, sv, sg),
                            )
                        )
    for k in (1,):  # the definition asks for at least one opponent
        for a in (2, 4, 6, 8, 10, np.inf):
            for b in (1, 2, 3, 4, np.inf):
                if (a, b) != (2, 1) and not (a == np.inf and b == np.inf):  # keep the influence alternative
                    D.append(
                        (
                            f"influence: n_opp_passed >= {k} | crossed | beyond | line_retreat_m >= {a} "
                            f"| nearest_opp_retreat_delta_mps >= {b}",
                            influence(k, a, b),
                        )
                    )
    if SITUATIONAL:  # far from the goal, a short dynamic movement is not enough

        def far_ge(col, t, g):
            return lambda d: (d["start_goalLine_distance_m"] <= g) | (d[col] >= t)

        for g in (30, 40, 50):
            D += [
                (f"situational: peak_velocity >= {v} if start_goalLine_distance_m > {g}", far_ge("peak_velocity", v, g))
                for v in (21, 23, 25)
            ]
            D += [
                (f"situational: distance_m >= {L} if start_goalLine_distance_m > {g}", far_ge("distance_m", L, g))
                for L in (6, 8, 10, 12)
            ]
    # Specific to runs in behind, not part of the definition
    for col in (
        "line_gap_min_m",
        "line_gap_end_m",
        "line_gap_start_m",
        "end_goal_distance_m",
        "end_goalLine_distance_m",
        "start_goal_distance_m",
        "abs_y_end",
        "duration_s",
        "start_velocity",
        "pre_run_start_vel",
        "start_nearest_opponent_m",
        "min_nearest_opponent_m",
    ):
        R += [(f"{col} <= {t}", at_most(col, t)) for t in quantiles(df, col)]
    for col in (
        "ball_x_rel_end_m",
        "ball_x_rel_start_m",
        "duration_s",
        "start_nearest_opponent_m",
        "min_nearest_opponent_m",
    ):
        R += [(f"{col} >= {t}", at_least(col, t)) for t in quantiles(df, col)]
    R += [
        ("third_start in M/A", lambda d: d["third_start"].isin(["M", "A"])),
        ("third_end in M/A", lambda d: d["third_end"].isin(["M", "A"])),
        ("third_end == A", lambda d: d["third_end"] == "A"),
        ("crossed_line | beyond_line_end", lambda d: d["crossed_line"] | d["beyond_line_end"]),
        ("alive_frac_run == 1", at_least("alive_frac_run", 1)),
    ]
    R += [(f"end_teammates_within_10m <= {t}", at_most("end_teammates_within_10m", t)) for t in (0, 1)]
    for col in [
        c
        for c in df.columns
        if c.startswith(("start_", "end_"))
        and ("within" in c or "proximity" in c or "weighted" in c)
        and c != "end_teammates_within_10m"
    ]:
        R += [(f"{col} <= {t}", at_most(col, t)) for t in quantiles(df, col)]
        R += [(f"{col} >= {t}", at_least(col, t)) for t in quantiles(df, col)]
    return D, R


def score(kept, ann):
    r = run_level.evaluate(kept.assign(score=1.0), ann)
    return (
        r["recall"],
        r["precision"],
        (2 * r["recall"] * r["precision"] / (r["recall"] + r["precision"]) if r["recall"] + r["precision"] else 0.0),
    )


def criterion(name):
    """Criterion of a rule name; a criterion is chosen at most once."""
    for op in (" >=", " <=", " <", " in", " ==", " |"):
        name = name.split(op)[0]
    return name


FORCED = ("influence: n_opp_passed",)  # criteria of the definition that are always tightened (if not worse)


def greedy(df, ann, group, mask):
    """Greedy forward selection within one group.

    Args:
        df: Training segments.
        ann: Annotations of the training matches.
        group: Candidate rules (name, function).
        mask: Segments kept before this group.

    Returns:
        The chosen rules as (name, training F1) and the mask after them.
    """
    chosen = []
    _, _, best = score(df[mask], ann)
    for _ in range(MAX_STEPS):
        results = []
        for name, f in group:
            if criterion(name) in {criterion(n) for n, _ in chosen}:
                continue
            m = mask & f(df).fillna(False).to_numpy()
            rec, prec, f1 = score(df[m], ann)
            if rec >= RECALL_FLOOR:
                results.append((f1, name, m))
        if not results:
            break
        f1, name, m = max(results, key=lambda x: x[0])
        if f1 - best < MIN_GAIN:
            break
        chosen.append((name, round(f1, 4)))
        best, mask = f1, m
    for forced in FORCED:
        if forced in {criterion(n) for n, _ in chosen}:
            continue
        results = []
        for name, f in group:
            if criterion(name) != forced:
                continue
            m = mask & f(df).fillna(False).to_numpy()
            rec, prec, f1 = score(df[m], ann)
            if rec >= RECALL_FLOOR and f1 >= best:  # never worsens the training F1
                results.append((f1, name, m))
        if results:
            f1, name, m = max(results, key=lambda x: x[0])
            chosen.append((name, round(f1, 4)))
            best, mask = f1, m
    return chosen, mask


def search(df, ann):
    """Runs the search on the given segments: first the definition group, then the RiB group."""
    D, R = candidates_all
    mask = np.ones(len(df), dtype=bool)
    d_rules, mask_d = greedy(df, ann, D, mask)
    r_rules, mask_r = greedy(df, ann, R, mask_d)
    return d_rules, r_rules


def apply(df, rule_names):
    """Mask of the segments that pass all named rules."""
    D, R = candidates_all
    lookup = dict(D + R)
    mask = np.ones(len(df), dtype=bool)
    for name in rule_names:
        mask &= lookup[name](df).fillna(False).to_numpy()
    return mask


def search_fold(match):
    """Search without one held-out match (None: on all matches)."""
    ann = run_level.load_annotations()
    if match is None:
        return None, search(BASE, ann)
    train = BASE[BASE.match_id != match].reset_index(drop=True)
    return match, search(train, ann[ann.match_id != match])


BASE = load_base()
candidates_all = candidates(BASE)  # quantile thresholds from the full base set

if __name__ == "__main__":
    ann = run_level.load_annotations()
    matches = sorted(BASE.match_id.unique())
    with ProcessPoolExecutor(max_workers=len(matches) + 1) as pool:
        results = dict(pool.map(search_fold, matches + [None]))

    pooled = {"base (lowestFN)": [], "+ definition": [], "+ RiB filters": []}
    report = {"recall_floor": RECALL_FLOOR, "folds": {}}
    for m in matches:
        d_rules, r_rules = results[m]
        test = BASE[BASE.match_id == m].reset_index(drop=True)
        dn, rn = [n for n, _ in d_rules], [n for n, _ in r_rules]
        pooled["base (lowestFN)"].append(test)
        pooled["+ definition"].append(test[apply(test, dn)])
        pooled["+ RiB filters"].append(test[apply(test, dn + rn)])
        fold = rules_eval.run_metrics(test[apply(test, dn + rn)], ann[ann.match_id == m])
        report["folds"][m] = {
            "definition": d_rules,
            "rib": r_rules,
            "heldout": {k: fold[k] for k in ("kept", "tp", "fp", "precision", "recall", "f1")},
        }
        print(f"  held-out {m}: P {fold['precision']:.3f} R {fold['recall']:.3f} F1 {fold['f1']:.3f}")
        print(f"\n--- held out {m}\n  D: {d_rules}\n  R: {r_rules}")

    print("\n===== held-out (pooled over the 4 folds), run level")
    rows = []
    for stage, parts in pooled.items():
        r = rules_eval.run_metrics(pd.concat(parts), ann)
        rows.append(dict(stage=stage, **{k: r[k] for k in ("kept", "tp", "fp", "fn", "precision", "recall", "f1")}))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    spread = pd.DataFrame([report["folds"][m]["heldout"] for m in matches])
    print(
        "per-fold spread (mean +- SD): "
        + ", ".join(f"{k} {spread[k].mean():.3f} +- {spread[k].std():.3f}" for k in ("precision", "recall", "f1"))
    )

    d_rules, r_rules = results[None]
    print(f"\n===== fitted on all 4 matches\n  D: {d_rules}\n  R: {r_rules}")
    report["all"] = {"definition": d_rules, "rib": r_rules}
    report["heldout"] = rows
    with open(f"{OUT}_floor{RECALL_FLOOR}.json", "w") as f:
        json.dump(report, f, indent=1, default=float)
