"""
find_boxes.py

Finds the box around the aircraft / bird / drone in the photos of dataset/ that don't
have one yet, and saves them to dataset/boxes.csv. preprocess.py crops around these boxes.

You only need this if:
    - dataset/boxes.csv is missing (then every photo gets a box: about 50 minutes), or
    - you added photos to dataset/ (then only those: a few seconds each).
Photos that already have a box are never done again.

It uses Grounding DINO, a pretrained detector that finds whatever a text prompt names
(settings in config.py: DETECTOR_MODEL, DETECTOR_PROMPT, DETECTOR_MIN_SCORE). Only the box
is used: the class always comes from the photo's folder.

Usage (from the project folder):
    pip install transformers        (once; the rest of the project doesn't need it)
    python find_boxes.py
Then set FORCE_REPROCESS and FORCE_RETRAIN to True in config.py, run the notebook once (the photos are
cropped with the new boxes and a new model is trained), and set both back to False.
"""

import csv
import os
import time

from PIL import Image

import config

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# The columns of dataset/boxes.csv
# width/height = size of the photo after the bottom strip is cut off (the box is measured on that)
# score = how sure the detector was (0-1); fallback = True if nothing was found (box = whole photo)
BOX_COLUMNS = ["filename", "width", "height", "x0", "y0", "x1", "y1", "score", "fallback"]

# Save boxes.csv after every this many photos, so stopping halfway loses little work
SAVE_EVERY = 100


def boxes_path():
    return os.path.join(config.DATASET_DIR, "boxes.csv")


def all_photos():
    """[(file name, full path)] of every photo in dataset/<split>/<class>/"""
    photos = []
    for split in SPLITS:
        split_dir = os.path.join(config.DATASET_DIR, split)
        if not os.path.isdir(split_dir):
            continue
        for label in sorted(os.listdir(split_dir)):
            label_dir = os.path.join(split_dir, label)
            if not os.path.isdir(label_dir):
                continue  # skip files like .DS_Store
            for filename in sorted(os.listdir(label_dir)):
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    photos.append((filename, os.path.join(label_dir, filename)))
    return photos


def read_boxes():
    """{file name: row} from dataset/boxes.csv ({} if it doesn't exist)"""
    if not os.path.exists(boxes_path()):
        return {}
    with open(boxes_path()) as f:
        return {row["filename"]: row for row in csv.DictReader(f)}


def save_boxes(boxes):
    """Write all boxes to dataset/boxes.csv, sorted by file name (via a temporary file,
    so boxes.csv is never left half-written)."""
    temporary = boxes_path() + ".tmp"
    with open(temporary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BOX_COLUMNS)
        writer.writeheader()
        for filename in sorted(boxes):
            writer.writerow(boxes[filename])
    os.replace(temporary, boxes_path())


def open_photo(path):
    # Open as RGB and cut off the bottom strip, exactly like preprocess.py does
    img = Image.open(path).convert("RGB")
    width, height = img.size
    return img.crop((0, 0, width, int(height * (1 - config.CROP_BOTTOM))))


def find_boxes():
    photos = all_photos()
    boxes = read_boxes()

    # Every file name must be unique: boxes.csv finds a photo's box by its file name
    names = [filename for filename, _ in photos]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise SystemExit(f"These file names are used more than once in {config.DATASET_DIR}/: "
                         f"{', '.join(duplicates[:10])}. Rename them first.")

    missing = [(filename, path) for filename, path in photos if filename not in boxes]
    if not missing:
        print(f"All {len(photos)} photos have a box in {boxes_path()}. Nothing to do.")
        return
    print(f"{len(missing)} of {len(photos)} photos have no box yet.")

    # Imported here, so the check above works without these packages
    import torch
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except ImportError:
        raise SystemExit("find_boxes.py needs the transformers package: pip install transformers")

    if torch.backends.mps.is_available():
        device = torch.device("mps")    # Mac GPU
    elif torch.cuda.is_available():
        device = torch.device("cuda")   # NVIDIA GPU
    else:
        device = torch.device("cpu")
    print(f"Loading {config.DETECTOR_MODEL} on {device} ... (downloaded once, about 700 MB)")
    processor = AutoProcessor.from_pretrained(config.DETECTOR_MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(config.DETECTOR_MODEL).to(device).eval()

    start = time.time()
    num_fallback = 0
    for i, (filename, path) in enumerate(missing):
        img = open_photo(path)
        width, height = img.size

        inputs = processor(images=img, text=config.DETECTOR_PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=config.DETECTOR_MIN_SCORE,
            text_threshold=config.DETECTOR_MIN_SCORE, target_sizes=[(height, width)],
        )[0]

        if len(result["scores"]) > 0:
            # Keep only the box the detector is most sure about
            best = int(result["scores"].argmax())
            x0, y0, x1, y1 = [float(v) for v in result["boxes"][best].tolist()]
            score, fallback = float(result["scores"][best]), False
        else:
            # Nothing found: the box is the whole photo
            x0, y0, x1, y1, score, fallback = 0.0, 0.0, width, height, 0.0, True
            num_fallback += 1

        boxes[filename] = {
            "filename": filename, "width": width, "height": height,
            "x0": round(max(0.0, x0), 1), "y0": round(max(0.0, y0), 1),
            "x1": round(min(width, x1), 1), "y1": round(min(height, y1), 1),
            "score": round(score, 3), "fallback": fallback,
        }

        # Save now and then (running it again continues where it stopped), and show progress
        if (i + 1) % SAVE_EVERY == 0 or i + 1 == len(missing):
            save_boxes(boxes)
            per_photo = (time.time() - start) / (i + 1)
            print(f"{i + 1} / {len(missing)} photos | {per_photo:.2f} s per photo | "
                  f"~{per_photo * (len(missing) - i - 1) / 60:.0f} min left | {num_fallback} with nothing found",
                  flush=True)

    print(f"Saved {boxes_path()} ({len(boxes)} boxes).")
    print("Now set FORCE_REPROCESS and FORCE_RETRAIN to True in config.py, run the notebook once "
          "(new crops + a new model), then set both back to False.")


if __name__ == "__main__":
    find_boxes()
