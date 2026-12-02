"""
detect_objects.py

Finds the aircraft / bird / drone in every image of a subset, so preprocess.py
can crop the image around it (the model then learns from the object, not from
the background scene).

It uses Grounding DINO, a pretrained detector that finds whatever a text prompt
names. The same prompt is used for every image, whatever its class, and only the
box position is used: the label still comes from the subset CSV.

The boxes are saved to data/boxes/<subset name>.csv and reused next time,
because detection is slow (it is a big model).

Usage:
    python detect_objects.py            (the subset that config.py describes)
    or from preprocess.py: detect_objects.detect_boxes(subset_csv)
"""

import csv
import os
import time

import torch
from PIL import Image

# All settings (detector, prompt, minimum score, ...) are in config.py, section 4
import config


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
    return img.crop((0, 0, width, int(height * (1 - config.CROP_BOTTOM))))


def detect_boxes(subset_csv):
    """Detect one object box per image. Returns the path of the box CSV."""
    subset_name = os.path.splitext(os.path.basename(subset_csv))[0]
    out_path = os.path.join(config.BOXES_DIR, f"{subset_name}.csv")
    if config.DETECTOR_LIMIT is None and os.path.exists(out_path) and not config.FORCE_REDETECT:
        print(f"Boxes already detected: {out_path}")
        return out_path

    # Imported here so the rest of the project works without transformers
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = pick_device()
    print(f"Loading {config.DETECTOR_MODEL} on {device} ...")
    processor = AutoProcessor.from_pretrained(config.DETECTOR_MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(config.DETECTOR_MODEL).to(device).eval()

    with open(subset_csv) as f:
        rows = list(csv.DictReader(f))
    if config.DETECTOR_LIMIT is not None:
        rows = rows[:config.DETECTOR_LIMIT]
        out_path = os.path.join(config.BOXES_DIR, f"{subset_name}_first{config.DETECTOR_LIMIT}.csv")

    os.makedirs(config.BOXES_DIR, exist_ok=True)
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

            inputs = processor(images=img, text=config.DETECTOR_PROMPT, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=config.DETECTOR_MIN_SCORE, text_threshold=config.DETECTOR_MIN_SCORE,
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
    import make_subset
    detect_boxes(make_subset.make_subset())
