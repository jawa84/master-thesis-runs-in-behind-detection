"""Copies the trained models and predictions of the thesis from resources/trained into data/results.

The scripts load a model that already exists at its output path and train it otherwise. After this script, the
results can therefore be reproduced without training. To train everything yourself, do not run it. Files that already
exist in data/results are kept, unless --overwrite is given.

Usage (any environment):
    python src_utils/use_trained_models.py [--overwrite]

Output: data/results/gnn, data/results/pipeline/models and data/results/xgBoost/final
"""

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE = REPO_ROOT / "resources/trained"
TARGET = REPO_ROOT / "data/results"


def main(overwrite):
    copied = kept = 0
    for file in sorted(f for f in SOURCE.rglob("*") if f.is_file()):
        target = TARGET / file.relative_to(SOURCE)
        if target.exists() and not overwrite:
            kept += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        copied += 1
    print(f"{copied} files copied to {TARGET}, {kept} existing files kept")


if __name__ == "__main__":
    main("--overwrite" in sys.argv[1:])
