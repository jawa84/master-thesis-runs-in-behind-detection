"""Pipeline step 4: combines the model scores and writes the proposed runs in behind. Uses no labels.

Settings from pipeline_config.json: "models" (one model or an ensemble) and "keep_share" (operating points). An
ensemble averages the percentile rank of each model's score among the candidates of the match. At each operating
point, the top keep_share of the candidates are kept, the share that the operating point kept on the held-out
matches of the evaluation. The kept segments of a player are merged into events; the event score is the maximum.

Usage (environment ``xgboost``):
    python step4_output.py <match_id>

Outputs (data/results/pipeline/<match_id>/): candidates_scored.csv (every candidate with its score) and
rib_proposals_<point>.csv (merged events at each operating point)
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step2_rules import OUT_DIR, to_events

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_config.json")


def main(match_id):
    """Writes the scored candidates and the proposals of every operating point."""
    with open(CONFIG) as file:
        config = json.load(file)
    out_dir = os.path.join(OUT_DIR, match_id)
    candidates = pd.read_csv(os.path.join(out_dir, "candidates.csv"), low_memory=False)
    scores = []
    for model in config["models"]:
        s = pd.read_csv(os.path.join(out_dir, f"scores_{model}.csv")).set_index("runId")["proba"]
        s = s.reindex(candidates.runId)
        scores.append(s.rank(pct=True) if len(config["models"]) > 1 else s)
    candidates["score"] = pd.concat(scores, axis=1).mean(axis=1).to_numpy()
    candidates.to_csv(os.path.join(out_dir, "candidates_scored.csv"), index=False)
    for point, share in config["keep_share"].items():
        n_keep = max(1, int(round(share * len(candidates))))
        kept = candidates.nlargest(n_keep, "score")
        events = to_events(kept).sort_values("score", ascending=False)
        events.to_csv(os.path.join(out_dir, f"rib_proposals_{point}.csv"), index=False)
        print(
            f"{match_id} [{point}]: kept {n_keep} of {len(candidates)} candidates -> "
            f"{len(events)} proposed runs in behind"
        )


if __name__ == "__main__":
    main(sys.argv[1])
