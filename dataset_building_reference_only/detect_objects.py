"""
detect_objects.py

Finds the aircraft / bird / drone in every image of a subset, so preprocess.py
(through dataset/boxes.csv) can crop the image around it (the model then learns from the object, not from
the background scene).

It uses Grounding DINO, a pretrained detector that finds whatever a text prompt
names. The same prompt is used for every image, whatever its class, and only the
box position is used: the label still comes from the subset CSV.

The boxes are saved to data/boxes/<subset name>.csv and reused next time,
because detection is slow (it is a big model).

Usage (from the project folder; needs: pip install -r dataset_building_reference_only/requirements.txt):
    python dataset_building_reference_only/detect_objects.py      (about 50 minutes for 4,305 photos on a Mac GPU)
"""

import csv
import os
import time

import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The subset to find the objects in (made by make_subset.py)
SUBSET_CSV = "data/subsets/subset_4305_8ef39b.csv"

# Where the boxes are saved (build_dataset.py copies them to dataset/boxes.csv)
BOXES_DIR = "data/boxes"

# The pretrained detector (Grounding DINO: finds whatever the prompt names).
# Downloaded once from Hugging Face, about 700 MB.
DETECTOR_MODEL = "IDEA-Research/grounding-dino-tiny"

# What the detector looks for: lowercase, each item ending with a period
DETECTOR_PROMPT = "airplane. helicopter. bird. drone."

# Boxes the detector is less sure about than this (0-1) are ignored.
# If no box is left, the whole photo is used ("fallback").
DETECTOR_MIN_SCORE = 0.3

# Must be the same as CROP_BOTTOM in config.py: the box is measured on the photo
# after the bottom strip is cut off, exactly like preprocess.py cuts it
CROP_BOTTOM = 0.04

# None = every photo. A number (e.g. 20) = only the first few, to time it.
DETECTOR_LIMIT = None

# True = detect again even if the box file already exists
FORCE_REDETECT = False


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")   # Mac GPU
    if torch.cuda.is_available():
        return torch.device("cuda")  # NVIDIA GPU
    return torch.device("cpu")


def open_image(path):
    # Open as RGB and cut off the bottom strip, exactly like preprocess.py does
    img = Image.open(path).convert("RGB")
    width, height = img.size
    return img.crop((0, 0, width, int(height * (1 - CROP_BOTTOM))))


def detect_boxes(subset_csv):
    """Detect one object box per image. Returns the path of the box CSV."""
    subset_name = os.path.splitext(os.path.basename(subset_csv))[0]
    out_path = os.path.join(BOXES_DIR, f"{subset_name}.csv")
    if DETECTOR_LIMIT is None and os.path.exists(out_path) and not FORCE_REDETECT:
        print(f"Boxes already detected: {out_path}")
        return out_path

    # Imported here so the rest of the project works without transformers
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = pick_device()
    print(f"Loading {DETECTOR_MODEL} on {device} ...")
    processor = AutoProcessor.from_pretrained(DETECTOR_MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR_MODEL).to(device).eval()

    with open(subset_csv) as f:
        rows = list(csv.DictReader(f))
    if DETECTOR_LIMIT is not None:
        rows = rows[:DETECTOR_LIMIT]
        out_path = os.path.join(BOXES_DIR, f"{subset_name}_first{DETECTOR_LIMIT}.csv")

    os.makedirs(BOXES_DIR, exist_ok=True)
    fields = ["filepath", "label", "split", "width", "height",
              "x0", "y0", "x1", "y1", "score", "found", "fallback"]
    start = time.time()
    num_fallback = 0
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            img = open_image(row["filepath"])
            width, height = img.size

            inputs = processor(images=img, text=DETECTOR_PROMPT, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=DETECTOR_MIN_SCORE, text_threshold=DETECTOR_MIN_SCORE,
                target_sizes=[(height, width)],
            )[0]

            if len(result["scores"]) > 0:
                # Keep only the box the detector is most sure about
                best = int(result["scores"].argmax())
                x0, y0, x1, y1 = [float(v) for v in result["boxes"][best].tolist()]
                score = float(result["scores"][best])
                found = result["text_labels"][best] if "text_labels" in result else result["labels"][best]
                fallback = False
            else:
                # Nothing found: use the whole image
                x0, y0, x1, y1, score, found, fallback = 0.0, 0.0, width, height, 0.0, "", True
                num_fallback += 1

            writer.writerow({
                "filepath": row["filepath"], "label": row["label"], "split": row["split"],
                "width": width, "height": height,
                "x0": round(max(0.0, x0), 1), "y0": round(max(0.0, y0), 1),
                "x1": round(min(width, x1), 1), "y1": round(min(height, y1), 1),
                "score": round(score, 3), "found": found, "fallback": fallback,
            })

            if (i + 1) % 100 == 0 or i + 1 == len(rows):
                per_image = (time.time() - start) / (i + 1)
                left = per_image * (len(rows) - i - 1)
                print(f"{i + 1} / {len(rows)} images | {per_image:.2f} s per image | "
                      f"~{left / 60:.0f} min left | {num_fallback} with no box", flush=True)

    print(f"Saved boxes to {out_path}")
    return out_path


if __name__ == "__main__":
    detect_boxes(SUBSET_CSV)
