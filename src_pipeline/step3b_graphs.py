"""Pipeline step 3b: graph sequences of the candidates, for the GNN. Uses no labels.

Same construction as src_GNN/build_graphs.py.

Usage (environment ``discretization``):
    python step3b_graphs.py <match_id>

Output: data/results/pipeline/<match_id>/graphs_<match_id>.npz (is_gt is a placeholder 0)
"""

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/src_GNN")
import build_graphs

OUT_DIR = f"{ROOT}/data/results/pipeline"

if __name__ == "__main__":
    match_id = sys.argv[1]
    runs = pd.read_csv(
        os.path.join(OUT_DIR, match_id, "candidates.csv"),
        usecols=["runId", "half", "team_ha", "xID", "start_frame", "end_frame", "attack_sign"],
    )
    build_graphs.OUTPUT_DIR = os.path.join(OUT_DIR, match_id)
    build_graphs.build_match(match_id, runs.assign(is_gt=0))
