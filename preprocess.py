"""
preprocess.py

Prepares the photos in dataset/ for training. For every photo it:
    1. cuts off the bottom strip (watermark),
    2. crops a square around the aircraft / bird / drone (if CROP_TO_OBJECT is on;
       the box comes from dataset/boxes.csv),
    3. resizes it and saves it, in the same <split>/<class>/ folders:

    processed_data/<folder name>/train/military/...
    processed_data/<folder name>/train/civilian/...
    processed_data/<folder name>/train/neither/...
    (same for val/ and test/)

The folder name is the dataset's name, plus the crop settings when cropping, e.g.
    dataset                   (whole photos)
    dataset_cropped_p30_m20   (cropped, CROP_PADDING 0.3, MIN_CROP_FRACTION 0.2)
so every crop setting gets its own folder (and the notebook trains a separate model for it).

Usage:
    1. Change the settings in config.py (section 5) if you want to.
    2. Run:  python preprocess.py
"""

import csv
import os
import shutil

from PIL import Image

# All settings (crop, image size, ...) are in config.py, section 5
import config

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


# ---------------------------------------------------------------------------
# The output folder's name
# ---------------------------------------------------------------------------
def processed_folder_name():
    """dataset, or dataset_cropped_p30_m20 when cropping."""
    name = os.path.basename(os.path.normpath(config.DATASET_DIR))
    if config.CROP_TO_OBJECT:
        # p = padding in %, m = minimum crop size in % of the shorter side
        name += f"_cropped_p{round(config.CROP_PADDING * 100)}_m{round(config.MIN_CROP_FRACTION * 100)}"
    return name


def read_boxes():
    """{file name: (x0, y0, x1, y1)} from dataset/boxes.csv. Stops with a clear message if it's missing."""
    boxes_csv = os.path.join(config.DATASET_DIR, "boxes.csv")
    if not os.path.exists(boxes_csv):
        raise SystemExit(
            f"{boxes_csv} is missing, so the photos can't be cropped around the object.\n"
            "Either:\n"
            "  - make the boxes:   pip install transformers\n"
            "                      python find_boxes.py        (about 50 minutes for all 4,693 photos)\n"
            "  - or don't crop:    set CROP_TO_OBJECT = False in config.py"
        )
    with open(boxes_csv) as f:
        return {b["filename"]: tuple(float(b[k]) for k in ("x0", "y0", "x1", "y1"))
                for b in csv.DictReader(f)}


# ---------------------------------------------------------------------------
# Process one image: open -> crop bottom -> crop around the object -> resize -> save
# ---------------------------------------------------------------------------
def square_around(box, width, height):
    """
    A square (left, top, right, bottom) around the box (x0, y0, x1, y1),
    CROP_PADDING bigger than the box, kept inside the image.
    """
    x0, y0, x1, y1 = box
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2

    # Side of the square: the longer side of the box plus the padding,
    # but not smaller than MIN_CROP_FRACTION of the image
    side = max(x1 - x0, y1 - y0) * (1 + config.CROP_PADDING)
    side = max(side, config.MIN_CROP_FRACTION * min(width, height))

    # It can't be bigger than the image (then it is cut to the image's size)
    crop_width, crop_height = min(side, width), min(side, height)

    # Center it on the object, then slide it back inside the image if it sticks out
    left = min(max(center_x - crop_width / 2, 0), width - crop_width)
    top = min(max(center_y - crop_height / 2, 0), height - crop_height)
    return (round(left), round(top), round(left + crop_width), round(top + crop_height))


def process_image(in_path, out_path, box=None):
    # Open the image and make sure it has 3 color channels (some are PNG/grayscale)
    img = Image.open(in_path).convert("RGB")

    # Crop: keep everything except the bottom strip
    # crop() takes (left, top, right, bottom)
    width, height = img.size
    new_height = int(height * (1 - config.CROP_BOTTOM))
    img = img.crop((0, 0, width, new_height))

    # Crop to a square around the object (box from detect_objects.py,
    # measured on this same bottom-cut image)
    if box is not None:
        img = img.crop(square_around(box, width, new_height))

    # Resize to the final size
    img = img.resize((config.PROCESSED_IMAGE_SIZE, config.PROCESSED_IMAGE_SIZE))

    # Save as a JPG
    img.save(out_path, "JPEG", quality=95)


# ---------------------------------------------------------------------------
# Process every photo in dataset/
# ---------------------------------------------------------------------------
def preprocess():
    # Output folder, e.g. processed_data/dataset_cropped_p30_m20
    out_dir = os.path.join(config.PROCESSED_DIR, processed_folder_name())

    # If the photos were already processed with these settings, don't do it again
    if os.path.exists(out_dir) and not config.FORCE_REPROCESS:
        print(f"Already processed: {out_dir}")
        return out_dir

    # The object boxes (only needed when cropping)
    boxes = read_boxes() if config.CROP_TO_OBJECT else {}

    # FORCE_REPROCESS: start from an empty folder, so photos deleted from dataset/ don't
    # stay behind, and the old mean/std (mean_std.json) is computed again
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
        print(f"Deleted the old {out_dir} (FORCE_REPROCESS is True)")

    # Every photo in dataset/<split>/<class>/ (sorted, so the order is the same everywhere)
    photos = []
    for split in SPLITS:
        split_dir = os.path.join(config.DATASET_DIR, split)
        for label in sorted(os.listdir(split_dir)):
            if not os.path.isdir(os.path.join(split_dir, label)):
                continue  # skip files like .DS_Store
            for filename in sorted(os.listdir(os.path.join(split_dir, label))):
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    photos.append((split, label, filename))

    no_box = []
    for i, (split, label, filename) in enumerate(photos):
        # Folder for this photo, e.g. processed_data/dataset_cropped_p30_m20/train/military
        folder = os.path.join(out_dir, split, label)
        os.makedirs(folder, exist_ok=True)

        # The photo's box. A photo without one (e.g. newly added) keeps the whole photo.
        box = None
        if config.CROP_TO_OBJECT:
            box = boxes.get(filename)
            if box is None:
                no_box.append(filename)

        # Keep the original file name, but always save as .jpg
        name = os.path.splitext(filename)[0] + ".jpg"
        process_image(os.path.join(config.DATASET_DIR, split, label, filename),
                      os.path.join(folder, name), box)

        # Show progress every 500 photos
        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1} / {len(photos)} photos")

    print(f"Done. Saved {len(photos)} photos to {out_dir}")
    if no_box:
        print(f"WARNING: {len(no_box)} photos have no box in boxes.csv, so they were NOT cropped "
              f"(whole photo used): {', '.join(no_box[:10])}{' ...' if len(no_box) > 10 else ''}\n"
              f"To crop them too: run `python find_boxes.py` to add their boxes, "
              f"then set FORCE_REPROCESS and FORCE_RETRAIN to True in config.py, run the notebook once, "
              f"and set both back to False.")
    return out_dir


# ---------------------------------------------------------------------------
# Run the script
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    preprocess()
