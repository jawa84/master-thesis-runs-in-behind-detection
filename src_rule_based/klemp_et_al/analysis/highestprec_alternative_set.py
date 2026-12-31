"""Compares the rule set of the search fitted on all four matches with the rules in rules_highestprec.py.

Usage (environment ``xgboost``), after ``python highestprec_search.py 0.84``:
    python highestprec_alternative_set.py
"""

import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al")
sys.path.insert(0, f"{REPO_ROOT}/src_rule_based/klemp_et_al/analysis")
import highestprec_search
import rules_eval
import rules_highestprec
import run_level

SEARCH = f"{REPO_ROOT}/data/results/rules/analysis/highestprec_search_floor0.84.json"
OUT = f"{REPO_ROOT}/data/results/rules/analysis/highestprec_alternative_set.out"
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def main():
    ann = run_level.load_annotations()
    rule_set = json.load(open(SEARCH))["all"]
    names = [n for n, _ in rule_set["definition"] + rule_set["rib"]]
    search_kept = highestprec_search.BASE[highestprec_search.apply(highestprec_search.BASE, names)]

    deployed = rules_eval.load_runs("coverIoU")
    for _, rule in rules_highestprec.RULES:
        deployed = rule(deployed)

    lines = [f"Search rule set fitted on all 4 matches ({SEARCH.rsplit('/', 1)[-1]}):"] + [f"  {n}" for n in names]
    for label, kept in (("search set (all 4 matches)", search_kept), ("deployed rules_highestprec", deployed)):
        metrics = rules_eval.run_metrics(kept, ann)
        lines.append(
            f"{label}: segments {len(kept)}, events {metrics['kept']}, found {metrics['tp']}/{len(ann)}, "
            f"P {metrics['precision']:.4f} R {metrics['recall']:.4f} F1 {metrics['f1']:.4f}"
        )
    search_ids, deployed_ids = set(search_kept.runId), set(deployed.runId)
    lines.append(
        f"segments shared {len(search_ids & deployed_ids)}, only in the search set "
        f"{len(search_ids - deployed_ids)}, only in the deployed set {len(deployed_ids - search_ids)}"
    )
    text = "\n".join(lines)
    print(text)
    with open(OUT, "w") as file:
        file.write(text + "\n")


if __name__ == "__main__":
    main()
