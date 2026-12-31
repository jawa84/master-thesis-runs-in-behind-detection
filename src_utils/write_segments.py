"""Writes the segment tables of the annotated matches with the discretization of the pipeline.

The segments are the movements of every player cut by src_discretization/discretisation.py, the same function as in
step 1 of the pipeline (src_pipeline/step1_segments.py). The tables carry no labels; src_utils/relabel_gt.py adds
them.

Usage (environment ``discretization``):
    python src_utils/write_segments.py [match ...]   (default: the four annotated matches)

Output: config.SEGMENTS_FILE + "<match>.csv" (data/results/features/segments/segments_<match>.csv)
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_features/features")
sys.path.insert(0, f"{REPO_ROOT}/src_pipeline")
import config
import step1_segments


def main(match_ids):
    os.makedirs(os.path.dirname(config.SEGMENTS_FILE), exist_ok=True)
    for match_id in match_ids:
        segments = step1_segments.segments(match_id)
        segments.to_csv(f"{config.SEGMENTS_FILE}{match_id}.csv", index=False)
        print(f"{match_id}: {len(segments)} segments", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or config.DEFAULT_MATCH_IDS)
