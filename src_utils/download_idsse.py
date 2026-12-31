"""Downloads the public IDSSE dataset (positions, events and match information of seven matches).

Bassek, M., Rein, R., Weber, H. & Memmert, D. (2025). An integrated dataset of spatiotemporal and event data in
elite soccer. Scientific Data, 12, 195. https://doi.org/10.1038/s41597-025-04505-y

The download uses floodlight (IDSSEDataset), which stores the files in its own data folder; they are then copied
under their original names into config.DATA_DIR.

Usage (environment ``discretization``):
    python src_utils/download_idsse.py

Output: data/datasets/data_idsse/DFL_0*_DFL-COM-*_DFL-MAT-<match>.xml (three files per match)
"""

import os
import shutil
import sys

from floodlight.io.datasets import IDSSEDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, f"{REPO_ROOT}/src_features/features")
import config

MATCH_IDS = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    for match_id in MATCH_IDS:
        dataset = IDSSEDataset(match_id=match_id)
        for name in (dataset._IDSSE_FILE_NAME_INFO, dataset._IDSSE_FILE_NAME_EVENT, dataset._IDSSE_FILE_NAME_POSITION):
            shutil.copyfile(os.path.join(dataset._data_dir, name), os.path.join(config.DATA_DIR, name))
        print(f"{match_id}: copied to {config.DATA_DIR}", flush=True)


if __name__ == "__main__":
    main()
