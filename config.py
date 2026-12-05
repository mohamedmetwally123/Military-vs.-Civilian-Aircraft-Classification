"""
config.py

ALL the settings of the project, in one place, in the order the notebook uses them:

    1. Folders       where the photos are and where results are saved
    2. Preprocessing cropping and resizing the photos   (preprocess.py, notebook section 4)
                     + the object boxes it crops around  (find_boxes.py)
    3. Loading       how the photos are fed to the CNN   (notebook section 6)
    4. Model         the CNN's size                      (notebook section 7)
    5. Training      how the CNN learns                  (notebook section 8)
    6. Plots/checks  how many pictures the notebook shows (does not change the model)
    7. Baseline      the simple model the CNN is compared with (notebook section 12)
    8. Redo switches normally all False

MOST PEOPLE ONLY CHANGE THESE:
    CROP_TO_OBJECT       crop around the aircraft/bird/drone (True) or use the whole photo (False)
    EPOCHS               how long to train
    NEITHER_LOSS_WEIGHT  how much the bird/drone photos count in training

After changing a setting: in the notebook, run the first code cell again (it reloads this file).

You never lose work by changing a setting: processed photos and trained models are saved in
folders named after their settings. Change a setting back and the old one is reused.

(The settings used to BUILD dataset/ are in the scripts in dataset_building_reference_only/, see dataset_building_reference_only/README.md.
 That folder is not used when you run the project.)
"""

# =============================================================================
# 1. FOLDERS
# =============================================================================

# The project's dataset (in the repo): the original photos in <split>/<class>/ folders,
# plus boxes.csv (the object box of every photo, used for cropping).
# The folders decide each photo's split and class: move a photo to move it.
DATASET_DIR = "dataset"

# Processed (cut + cropped + resized) photos made by preprocess.py, one folder per crop setting
PROCESSED_DIR = "processed_data"

# Trained models, one folder per combination of settings (with the plots of that model)
RUNS_DIR = "runs"


# =============================================================================
# 2. PREPROCESSING (preprocess.py, notebook section 4)
# Every photo: cut off the bottom strip -> crop around the object -> resize -> save.
# The crop settings are part of the folder name (e.g. dataset_cropped_p30_m20),
# so a different crop gets its own folder and its own trained model.
# =============================================================================

# Fraction of the photo's height cut off the bottom (removes the watermark strip).
# The boxes in dataset/boxes.csv are measured on the photo AFTER this cut (find_boxes.py uses
# this same value), so if you change it, make the boxes again (delete boxes.csv, run find_boxes.py).
CROP_BOTTOM = 0.04

# True = crop every photo to a square around its aircraft / bird / drone (box from
#        dataset/boxes.csv), so the model learns from the object, not from the background.
# False = keep the whole photo.
CROP_TO_OBJECT = True

# Room left around the object: 0.3 = the square is 30% bigger than the object's box.
# Smaller = tighter crop, less background. Larger = more context.
CROP_PADDING = 0.3

# The square is at least this fraction of the photo's shorter side, so a tiny bird or a
# far-away jet isn't blown up from just a few pixels.
MIN_CROP_FRACTION = 0.2

# Size (width = height, in pixels) of the processed photos saved on disk.
# The CNN may use a smaller size (IMAGE_SIZE below); this is the size of the files.
PROCESSED_IMAGE_SIZE = 224

# --- The object boxes (find_boxes.py) ---
# dataset/boxes.csv (in the repo) already has a box for every photo. find_boxes.py is only
# needed if boxes.csv is missing, or for photos added to dataset/ later: it finds the box of
# every photo that doesn't have one yet. Needs `pip install transformers`.

# The pretrained detector (Grounding DINO: finds whatever the prompt names).
# Downloaded once from Hugging Face, about 700 MB.
DETECTOR_MODEL = "IDEA-Research/grounding-dino-tiny"

# What the detector looks for: lowercase, each item ending with a period.
# Only the box is used, never the detector's guess of what the object is.
DETECTOR_PROMPT = "airplane. helicopter. bird. drone."

# Boxes the detector is less sure about than this (0-1) are ignored.
# If no box is left, the box is the whole photo (marked fallback = True in boxes.csv).
DETECTOR_MIN_SCORE = 0.3


# =============================================================================
# 3. LOADING THE DATA (notebook section 6)
# =============================================================================

# Size (width = height, in pixels) the CNN sees. The files stay PROCESSED_IMAGE_SIZE;
# they are only shrunk in memory while loading. 128 trains about 3x faster than 224.
IMAGE_SIZE = 128

# Photos per batch (the model does one weight update per batch)
BATCH_SIZE = 32

# Helper processes that load photos in parallel. Must stay 0 on a Mac in a notebook
# (helper processes can't use code defined in the notebook: they hang or crash).
NUM_WORKERS = 0

# Random seed: the same shuffle order and the same starting weights on every run
SEED = 42


# =============================================================================
# 4. MODEL (notebook section 7)
# Changing these trains a new model (the old one is kept).
# =============================================================================

# Number of filters in each conv block (one number = one block)
CHANNELS = [32, 64, 128, 256]

# Fraction of the features randomly switched off during training (against overfitting)
DROPOUT = 0.3


# =============================================================================
# 5. TRAINING (notebook section 8)
# Changing these trains a new model (the old one is kept).
# =============================================================================

# Step size of each weight update (0.001 is the usual starting value for AdamW).
# Too small = slow; too big = the loss jumps around.
LEARNING_RATE = 5e-4

# L2 regularization: gently pulls the weights toward 0 so the model can't memorize
WEIGHT_DECAY = 5e-4

# The MAXIMUM number of passes over all training photos
EPOCHS = 100

# Early stopping: stop if the val loss hasn't improved for this many epochs in a row
PATIENCE = 20

# How much each bird/drone photo counts in the training loss, compared with the others.
# 2.0 = twice as much (helps when birds/drones are mistaken for military).
NEITHER_LOSS_WEIGHT = 1.0


# =============================================================================
# 6. PLOTS AND CHECKS: how much the notebook shows. They do NOT change the model.
# =============================================================================

# Section 5: sample photos shown per class
NUM_SAMPLES = 5

# Section 6.5: one training batch shown as a GRID_SIZE x GRID_SIZE grid
GRID_SIZE = 4

# Section 8.5 (check only): the model must memorize this many photos in this many epochs.
# 96 = exactly 3 batches of 32 (a tiny last batch confuses BatchNorm).
OVERFIT_IMAGES = 96
OVERFIT_EPOCHS = 80

# Section 9.2: how many wrong val photos to show, and how many per row
NUM_MISTAKES_TO_SHOW = 40
COLUMNS = 8

# Section 10.1: first-layer filters per row
FILTER_COLUMNS = 8

# Section 10.2: feature maps shown for each block
MAPS_PER_BLOCK = 8

# Section 10.3: Grad-CAM of the most confident correct photos (split over the classes)
# and of the most confident mistakes
GRADCAM_CORRECT = 40
GRADCAM_MISTAKES = 4

# Section 10.3b: Grad-CAM of every mistake (up to this many), random correct photos per class,
# and "close calls" (correct, but with confidence below UNSURE_BELOW)
GRADCAM_MAX_MISTAKES = 60
GRADCAM_RANDOM_PER_CLASS = 8
GRADCAM_UNSURE = 16
UNSURE_BELOW = 0.60


# =============================================================================
# 7. BASELINE (notebook section 12): a simple model to compare the CNN with.
# Logistic regression on the raw pixels: no convolutions, no learned features.
# =============================================================================

# Each processed photo is shrunk to this size and flattened into one long row of numbers
# (32 x 32 x 3 colors = 3,072 numbers per photo)
BASELINE_IMAGE_SIZE = 32

# The regularization strengths tried. The one with the best VAL accuracy is kept
# (smaller C = stronger regularization = simpler model). The test set is used once, at the end.
BASELINE_C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1.0]


# =============================================================================
# 8. REDO SWITCHES: normally all False.
# Everything is saved and reused. Set one to True to make that step again anyway, run the notebook
# once, then set it back to False (otherwise it is redone on every run).
# After deleting, moving or adding photos in dataset/: set FORCE_REPROCESS and FORCE_RETRAIN to True.
# (The new model replaces the old one in the same runs/ folder: copy that folder first to keep it.)
# =============================================================================

FORCE_REPROCESS = False         # delete the processed photos and make them again from dataset/ (section 4)
FORCE_RECOMPUTE_STATS = False   # compute the mean/std of the training photos again (section 6.2)
FORCE_RETRAIN = False           # train again even if this model was already trained (section 8)
