"""
make_subset.py

Picks a small random subset of the aircraft dataset and saves it as a CSV file.
The CSV lists, for every chosen image: its file path, its label, and its split.
No images are copied - the CSV just points to the images in data/raw/dataset/.

Usage:
    1. Change the settings in config.py (section 2) if you want to.
    2. Run:  python make_subset.py
"""

import csv
import hashlib
import json
import os
import random

# All settings (subset size, seed, class shares, ...) are in config.py, section 2
import config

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
    if config.EXCLUDE_AUG and name.startswith("aug_"):
        return None

    # Every other image has a military aircraft in it
    return "military"


# ---------------------------------------------------------------------------
# Step 2: list every usable image, grouped by (split, label)
# ---------------------------------------------------------------------------
def collect_images():
    # images[("train", "military")] = [path1, path2, ...]
    images = {}
    for split in config.SPLIT_RATIOS:
        for label in config.CLASS_WEIGHTS:
            images[(split, label)] = []

    for split in config.SPLIT_RATIOS:
        folder = os.path.join(config.RAW_DIR, split)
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
        "total": config.SUBSET_TOTAL,
        "seed": config.SEED,
        "class_weights": config.CLASS_WEIGHTS,
        "split_ratios": config.SPLIT_RATIOS,
        "exclude_aug": config.EXCLUDE_AUG,
    }

    # The civilian split (if used): read it, and add its fingerprint to the settings,
    # so a different split file gives a different subset file name
    civilian_rows = None
    num_images = config.SUBSET_TOTAL
    if config.CIVILIAN_SPLIT_CSV:
        with open(config.CIVILIAN_SPLIT_CSV) as f:
            split_text = f.read()
        civilian_rows = [
            {"filepath": os.path.join(config.RAW_DIR, "train", row["filename"]),
             "label": "civilian", "split": row["split"]}
            for row in csv.DictReader(split_text.splitlines())
        ]
        settings["civilian_split"] = hashlib.md5(split_text.encode()).hexdigest()
        # Total number of images: the random civilian picks are replaced by the split file
        num_civilian_picked = sum(round(config.SUBSET_TOTAL * config.CLASS_WEIGHTS["civilian"] * r)
                                  for r in config.SPLIT_RATIOS.values())
        num_images = config.SUBSET_TOTAL - num_civilian_picked + len(civilian_rows)

    # Turn the settings into a short code, e.g. "a1b2c3".
    # Same settings -> same code -> same file name.
    settings_text = json.dumps(settings, sort_keys=True)
    code = hashlib.md5(settings_text.encode()).hexdigest()[:6]
    csv_path = os.path.join(config.SUBSET_DIR, f"subset_{num_images}_{code}.csv")

    # If this exact subset was already made, just reuse it
    if os.path.exists(csv_path) and not config.FORCE_REBUILD_SUBSET:
        print(f"Subset already exists: {csv_path}")
        return csv_path

    images = collect_images()
    rng = random.Random(config.SEED)  # our own random generator, so results repeat
    rows = []

    for split, split_ratio in config.SPLIT_RATIOS.items():
        for label, class_weight in config.CLASS_WEIGHTS.items():
            # How many images we want for this (split, label)
            wanted = round(config.SUBSET_TOTAL * class_weight * split_ratio)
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
        for split in config.SPLIT_RATIOS:
            count = sum(1 for row in civilian_rows if row["split"] == split)
            print(f"{split:5} civilian  {count:5} images (from {config.CIVILIAN_SPLIT_CSV}, replace the picks above)")

    # Save the CSV
    os.makedirs(config.SUBSET_DIR, exist_ok=True)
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
