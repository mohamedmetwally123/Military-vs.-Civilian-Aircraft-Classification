"""
dataset_building_reference_only/build_dataset.py

Builds the dataset/ folder that the project uses, from the original Hugging Face
dataset. You do NOT need to run this: dataset/ is already in the repo.
It is kept to show (and repeat) how dataset/ was made.

What it does:
    1. Reads the subset list made by make_subset.py (data/subsets/subset_4305_8ef39b.csv):
       4,305 photos with their class and split (civilian photos from the civilian split).
    2. Copies each original photo, unchanged, to dataset/<split>/<class>/<file name>.
    3. Writes dataset/boxes.csv: the object box of every photo (found by detect_objects.py),
       looked up by file name. preprocess.py uses it to crop around the object.

Usage (from the project folder, with the original dataset in data/raw/dataset/):
    python dataset_building_reference_only/build_dataset.py
"""

import csv
import hashlib
import os
import shutil
from collections import Counter

# The subset list and its object boxes (both made by the scripts in dataset_building_reference_only/)
SUBSET_CSV = "data/subsets/subset_4305_8ef39b.csv"
BOXES_CSV = "data/boxes/subset_4305_8ef39b.csv"

# Where the dataset is written
DATASET_DIR = "dataset"

# The columns kept in dataset/boxes.csv.
# width/height = size of the photo after the bottom 4% is cut off (the box is measured on that).
# score = how sure the detector was (0-1); fallback = True if nothing was found (box = whole photo).
BOX_COLUMNS = ["filename", "width", "height", "x0", "y0", "x1", "y1", "score", "fallback"]


def file_fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build_dataset():
    if os.path.exists(DATASET_DIR):
        raise SystemExit(f"{DATASET_DIR}/ already exists. Delete it first to build it again.")

    with open(SUBSET_CSV) as f:
        rows = list(csv.DictReader(f))
    with open(BOXES_CSV) as f:
        boxes = {b["filepath"]: b for b in csv.DictReader(f)}

    # 1-2. Copy every photo, unchanged, into dataset/<split>/<class>/
    box_rows = []
    for row in rows:
        filename = os.path.basename(row["filepath"])
        folder = os.path.join(DATASET_DIR, row["split"], row["label"])
        os.makedirs(folder, exist_ok=True)
        shutil.copyfile(row["filepath"], os.path.join(folder, filename))

        box = boxes[row["filepath"]]
        box_rows.append({"filename": filename, **{k: box[k] for k in BOX_COLUMNS[1:]}})

    # 3. The boxes, sorted by file name
    box_rows.sort(key=lambda b: b["filename"])
    with open(os.path.join(DATASET_DIR, "boxes.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BOX_COLUMNS)
        writer.writeheader()
        writer.writerows(box_rows)

    # Checks: every photo copied byte-for-byte, to the right folder, with a box
    names = [os.path.basename(r["filepath"]) for r in rows]
    assert len(names) == len(set(names)), "two photos have the same file name"
    for row in rows:
        copy = os.path.join(DATASET_DIR, row["split"], row["label"], os.path.basename(row["filepath"]))
        assert file_fingerprint(copy) == file_fingerprint(row["filepath"]), f"copy differs: {copy}"
    on_disk = Counter()
    for split in os.listdir(DATASET_DIR):
        if os.path.isdir(os.path.join(DATASET_DIR, split)):
            for label in os.listdir(os.path.join(DATASET_DIR, split)):
                on_disk[(split, label)] = len(os.listdir(os.path.join(DATASET_DIR, split, label)))
    assert on_disk == Counter((r["split"], r["label"]) for r in rows), "folder counts differ from the list"
    assert len(box_rows) == len(rows), "a photo has no box"

    print(f"Copied {len(rows)} photos to {DATASET_DIR}/ and wrote {DATASET_DIR}/boxes.csv")
    for split in ["train", "val", "test"]:
        print(f"  {split:5}", "  ".join(f"{label} {on_disk[(split, label)]}"
                                       for label in ["military", "civilian", "neither"]))
    print("Checks passed: every copy is identical to its original, in the right folder, with a box")


if __name__ == "__main__":
    build_dataset()
