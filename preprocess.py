"""
preprocess.py

Takes the images listed in a subset CSV (made by make_subset.py),
crops off the watermark strip at the bottom, crops around the object
(if CROP_TO_OBJECT is on), resizes them, and saves them into folders like this:

    data/processed/<folder name>/train/military/...
    data/processed/<folder name>/train/civilian/...
    data/processed/<folder name>/train/neither/...
    (same for val/ and test/)

The folder name is the subset's name, plus the crop settings when cropping, e.g.
    subset_4305_8ef39b                   (whole photos)
    subset_4305_8ef39b_cropped_p30_m20   (cropped, CROP_PADDING 0.3, MIN_CROP_FRACTION 0.2)
so every crop setting gets its own folder (and the notebook trains a separate model for it).

Usage:
    1. Change the settings in config.py (section 5) if you want to.
    2. Run:  python preprocess.py     (processes the subset that config.py describes)
"""

import csv
import os

from PIL import Image

# All settings (crop, image size, ...) are in config.py, section 5
import config


# ---------------------------------------------------------------------------
# The output folder's name
# ---------------------------------------------------------------------------
def processed_folder_name(subset_csv):
    """subset_4305_8ef39b, or subset_4305_8ef39b_cropped_p30_m20 when cropping."""
    name = os.path.splitext(os.path.basename(subset_csv))[0]
    if config.CROP_TO_OBJECT:
        # p = padding in %, m = minimum crop size in % of the shorter side
        name += f"_cropped_p{round(config.CROP_PADDING * 100)}_m{round(config.MIN_CROP_FRACTION * 100)}"
    return name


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
# Process every image in the subset CSV
# ---------------------------------------------------------------------------
def preprocess(subset_csv):
    # subset_csv: which subset CSV to process (from make_subset.make_subset())

    # Output folder, e.g. data/processed/subset_4305_8ef39b_cropped_p30_m20
    out_dir = os.path.join(config.PROCESSED_DIR, processed_folder_name(subset_csv))

    # If this subset was already processed with these settings, don't do it again
    if os.path.exists(out_dir) and not config.FORCE_REPROCESS:
        print(f"Already processed: {out_dir}")
        return out_dir

    # Read the list of images from the CSV
    with open(subset_csv) as f:
        rows = list(csv.DictReader(f))

    # The object boxes (detected once, then reused from data/boxes/)
    boxes = {}
    if config.CROP_TO_OBJECT:
        import detect_objects  # only needed when cropping
        with open(detect_objects.detect_boxes(subset_csv)) as f:
            for b in csv.DictReader(f):
                boxes[b["filepath"]] = tuple(float(b[k]) for k in ("x0", "y0", "x1", "y1"))

    for i, row in enumerate(rows):
        # Folder for this image, e.g. data/processed/subset_4305_8ef39b/train/military
        folder = os.path.join(out_dir, row["split"], row["label"])
        os.makedirs(folder, exist_ok=True)

        # Keep the original file name, but always save as .jpg
        name = os.path.splitext(os.path.basename(row["filepath"]))[0] + ".jpg"
        process_image(row["filepath"], os.path.join(folder, name), boxes.get(row["filepath"]))

        # Show progress every 200 images
        if (i + 1) % 200 == 0:
            print(f"Processed {i + 1} / {len(rows)} images")

    print(f"Done. Saved {len(rows)} images to {out_dir}")
    return out_dir


# ---------------------------------------------------------------------------
# Run the script: process the subset that config.py describes
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import make_subset
    preprocess(make_subset.make_subset())
