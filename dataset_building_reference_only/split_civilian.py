"""
split_civilian.py

Makes a new train/val/test split for the civilian (bg_commercial_*) images.

Why: in the original dataset, every civilian image in val/ and test/ is a
byte-for-byte copy of an image in train/. So there are only 1,695 different
civilian photos, all of them in train/. This script splits those 1,695 photos
so that each photo is in exactly one split.

Nothing is moved or deleted. The result is a list: dataset_building_reference_only/civilian_split.csv,
which make_subset.py uses.

Usage (from the project folder):
    python dataset_building_reference_only/split_civilian.py
"""

import csv
import hashlib
import os
import random

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The unzipped original dataset (see dataset_building_reference_only/download_original.py)
RAW_DIR = "data/raw/dataset"

# Photos listed here are left out (data cleaning). None = leave nothing out.
# (It lists no civilian photos, so it changes nothing; kept so the split can be repeated exactly.)
EXCLUSIONS_CSV = "dataset_building_reference_only/cleaning/exclusions_draft.csv"

# Where the split is saved (make_subset.py reads it)
CIVILIAN_SPLIT_CSV = "dataset_building_reference_only/civilian_split.csv"

# Share of the photos in each split, and the random seed (the same as make_subset.py)
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# Helpers for the checks at the end
# ---------------------------------------------------------------------------
def file_fingerprint(path):
    # Same fingerprint <=> the two files are byte-for-byte identical
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def look_alike_hash(path):
    # 64-bit "difference hash": photos that look almost the same get almost the same hash
    img = Image.open(path).convert("L").resize((9, 8), Image.LANCZOS)
    pixels = np.asarray(img, dtype=np.int16)
    return np.packbits((pixels[:, 1:] > pixels[:, :-1]).flatten())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def split_civilian():
    # Step 1: the real civilian photos = the bg_commercial_* files in train/
    train_folder = os.path.join(RAW_DIR, "train")
    names = sorted(
        f for f in os.listdir(train_folder)
        if f.lower().startswith("bg_commercial") and f.lower().endswith(IMAGE_EXTENSIONS)
    )
    print(f"Civilian photos in {train_folder}: {len(names)}")

    # Leave out anything on the exclusion list
    if EXCLUSIONS_CSV and os.path.exists(EXCLUSIONS_CSV):
        with open(EXCLUSIONS_CSV) as f:
            excluded = {row["filename"] for row in csv.DictReader(f)}
        before = len(names)
        names = [n for n in names if n not in excluded]
        print(f"Left out (on {EXCLUSIONS_CSV}): {before - len(names)}")

    # Step 2: shuffle with a fixed seed, then cut into train / val / test
    rng = random.Random(SEED)
    rng.shuffle(names)
    num_val = round(len(names) * SPLIT_RATIOS["val"])
    num_test = round(len(names) * SPLIT_RATIOS["test"])
    num_train = len(names) - num_val - num_test
    splits = {
        "train": sorted(names[:num_train]),
        "val": sorted(names[num_train:num_train + num_val]),
        "test": sorted(names[num_train + num_val:]),
    }

    # Step 3: save the list
    out_csv = CIVILIAN_SPLIT_CSV
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "split"])
        for split, split_names in splits.items():
            for name in split_names:
                writer.writerow([name, split])
    print(f"Saved {out_csv}")

    # Step 4: checks
    print()
    for split, split_names in splits.items():
        print(f"  {split:5}: {len(split_names)} photos")

    all_names = [n for split_names in splits.values() for n in split_names]
    assert len(all_names) == len(set(all_names)), "a photo is in more than one split"
    print("Check 1 passed: every photo is in exactly one split")

    paths = {s: [os.path.join(train_folder, n) for n in splits[s]] for s in splits}
    fingerprints = {s: {file_fingerprint(p) for p in paths[s]} for s in splits}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = fingerprints[a] & fingerprints[b]
        assert not shared, f"{len(shared)} identical files in both {a} and {b}"
    print("Check 2 passed: no identical file in two splits")

    hashes = {s: np.stack([look_alike_hash(p) for p in paths[s]]) for s in splits}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        close = 0
        for h in hashes[b]:
            bit_differences = np.unpackbits(np.bitwise_xor(hashes[a], h), axis=1).sum(axis=1)
            close += int((bit_differences <= 3).any())
        assert close == 0, f"{close} near-identical photos in both {a} and {b}"
    print("Check 3 passed: no near-identical photos in two splits")


if __name__ == "__main__":
    split_civilian()
