"""
make_subset.py

Picks a small random subset of the aircraft dataset and saves it as a CSV file.
The CSV lists, for every chosen image: its file path, its label, and its split.
No images are copied - the CSV just points to the images in data/raw/dataset/.

Usage (from the project folder):
    python dataset_building_reference_only/make_subset.py
"""

import csv
import hashlib
import json
import os
import random

# ---------------------------------------------------------------------------
# Settings (these made dataset/; change them only to make a different subset)
# ---------------------------------------------------------------------------

# The unzipped original dataset (see dataset_building_reference_only/download_original.py)
RAW_DIR = "data/raw/dataset"

# Where the subset list (CSV) is saved
SUBSET_DIR = "data/subsets"

# How many photos are picked in total (train + val + test), BEFORE the civilian photos
# are swapped for the civilian split. With the split the subset has 4,305 photos.
SUBSET_TOTAL = 4450

# Share of the subset each class gets (adds up to 1)
CLASS_WEIGHTS = {"military": 1840 / 4450, "civilian": 1840 / 4450, "neither": 770 / 4450}

# Share of the photos in each split (adds up to 1)
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}

# Random seed: the same seed picks exactly the same photos on every computer
SEED = 42

# True = skip the "aug_" military photos (edited copies of other photos)
EXCLUDE_AUG = True

# The civilian split made by split_civilian.py (None = the old random civilian picks,
# which include the copies between train/val/test)
CIVILIAN_SPLIT_CSV = "dataset_building_reference_only/civilian_split.csv"

# True = make the subset again even if its CSV already exists
FORCE_REBUILD_SUBSET = False


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# Step 1: decide the label of an image from its file name
# ---------------------------------------------------------------------------
def get_label(filename):
    name = filename.lower()

    if name.startswith("bg_commercial"):
        return "civilian"
    if name.startswith("bg_birds") or name.startswith("bg_drones"):
        return "neither"
    if name.startswith("bg_"):
        # bg_train_* / bg_test_* are satellite photos of airports -> not used
        return None
    if EXCLUDE_AUG and name.startswith("aug_"):
        return None

    # Every other image has a military aircraft in it
    return "military"


# ---------------------------------------------------------------------------
# Step 2: list every usable image, grouped by (split, label)
# ---------------------------------------------------------------------------
def collect_images():
    # images[("train", "military")] = [path1, path2, ...]
    images = {}
    for split in SPLIT_RATIOS:
        for label in CLASS_WEIGHTS:
            images[(split, label)] = []

    for split in SPLIT_RATIOS:
        folder = os.path.join(RAW_DIR, split)
        # sorted() so the order is the same on every computer -> same random pick
        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith(IMAGE_EXTENSIONS):
                continue  # skip the .txt label files
            label = get_label(filename)
            if label is None:
                continue
            images[(split, label)].append(os.path.join(folder, filename))

    return images


# ---------------------------------------------------------------------------
# Step 3: build the subset and write it to a CSV
# ---------------------------------------------------------------------------
def make_subset():
    # All the settings that affect which images get picked
    settings = {
        "total": SUBSET_TOTAL,
        "seed": SEED,
        "class_weights": CLASS_WEIGHTS,
        "split_ratios": SPLIT_RATIOS,
        "exclude_aug": EXCLUDE_AUG,
    }

    # The civilian split (if used): read it, and add its fingerprint to the settings,
    # so a different split file gives a different subset file name
    civilian_rows = None
    num_images = SUBSET_TOTAL
    if CIVILIAN_SPLIT_CSV:
        with open(CIVILIAN_SPLIT_CSV) as f:
            split_text = f.read()
        civilian_rows = [
            {"filepath": os.path.join(RAW_DIR, "train", row["filename"]),
             "label": "civilian", "split": row["split"]}
            for row in csv.DictReader(split_text.splitlines())
        ]
        settings["civilian_split"] = hashlib.md5(split_text.encode()).hexdigest()
        # Total number of images: the random civilian picks are replaced by the split file
        num_civilian_picked = sum(round(SUBSET_TOTAL * CLASS_WEIGHTS["civilian"] * r)
                                  for r in SPLIT_RATIOS.values())
        num_images = SUBSET_TOTAL - num_civilian_picked + len(civilian_rows)

    # Turn the settings into a short code, e.g. "a1b2c3".
    # Same settings -> same code -> same file name.
    settings_text = json.dumps(settings, sort_keys=True)
    code = hashlib.md5(settings_text.encode()).hexdigest()[:6]
    csv_path = os.path.join(SUBSET_DIR, f"subset_{num_images}_{code}.csv")

    # If this exact subset was already made, just reuse it
    if os.path.exists(csv_path) and not FORCE_REBUILD_SUBSET:
        print(f"Subset already exists: {csv_path}")
        return csv_path

    images = collect_images()
    rng = random.Random(SEED)  # our own random generator, so results repeat
    rows = []

    for split, split_ratio in SPLIT_RATIOS.items():
        for label, class_weight in CLASS_WEIGHTS.items():
            # How many images we want for this (split, label)
            wanted = round(SUBSET_TOTAL * class_weight * split_ratio)
            available = images[(split, label)]

            if wanted > len(available):
                raise SystemExit(
                    f"Not enough images for {label}/{split}: "
                    f"wanted {wanted}, only {len(available)} available."
                )

            # Pick `wanted` images at random (no repeats)
            for path in rng.sample(available, wanted):
                rows.append({"filepath": path, "label": label, "split": split})

            print(f"{split:5} {label:9} {wanted:5} images (of {len(available)} available)")

    # Swap the random civilian picks for the civilian split file.
    # (The civilian images are still picked above, only to keep the random
    # generator in step: that way military and neither get exactly the same
    # images as before.)
    if civilian_rows is not None:
        rows = [row for row in rows if row["label"] != "civilian"] + civilian_rows
        for split in SPLIT_RATIOS:
            count = sum(1 for row in civilian_rows if row["split"] == split)
            print(f"{split:5} civilian  {count:5} images (from {CIVILIAN_SPLIT_CSV}, replace the picks above)")

    # Save the CSV
    os.makedirs(SUBSET_DIR, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    # Save the settings next to the CSV so we always know how it was made
    with open(csv_path.replace(".csv", ".json"), "w") as f:
        json.dump(settings, f, indent=2)

    print(f"Saved {len(rows)} images to {csv_path}")
    return csv_path


# ---------------------------------------------------------------------------
# Run the script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    make_subset()
