"""
config.py

ALL the settings of the project, in one place, in the order the pipeline runs:

    1. Data          where the dataset comes from and where files are saved
    2. Subset        which photos are used                      (make_subset.py)
    3. Civilian split how the civilian photos are split          (split_civilian.py)
    4. Detection     finding the object in every photo           (detect_objects.py)
    5. Preprocessing cropping and resizing the photos            (preprocess.py)
    6. Loading       how the notebook feeds the photos to the CNN
    7. Model         the CNN's size
    8. Training      how the CNN learns
    9. Plots/checks  how many pictures the notebook shows (does not change the model)
   10. Rebuild switches (normally all False)

MOST PEOPLE ONLY CHANGE THESE:
    CROP_TO_OBJECT       crop around the aircraft/bird/drone (True) or use the whole photo (False)
    EPOCHS               how long to train
    NEITHER_LOSS_WEIGHT  how much the bird/drone photos count in training
    BUNDLED_CHECKPOINT   which saved model to load for the original 4450 subset

After changing a setting: in the notebook, run the first code cell again (it reloads this file).

You never lose work by changing a setting: subsets, processed images and trained models are
saved in folders named after their settings. Change a setting back and the old one is reused.
"""

# =============================================================================
# 1. DATA: where the dataset comes from and where files are saved
# =============================================================================

# The Hugging Face dataset the photos come from
HF_REPO = "Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset"

# The zip file inside that dataset (about 2.9 GB)
ZIP_NAME = "dataset.zip"

# Folder the zip file is downloaded to
DOWNLOAD_DIR = "data/raw"

# Folder the zip file is unzipped to (it has train/, val/, test/ folders inside)
RAW_DIR = "data/raw/dataset"

# Subset lists (CSV files) made by make_subset.py
SUBSET_DIR = "data/subsets"

# Object boxes found by detect_objects.py (one CSV per subset)
BOXES_DIR = "data/boxes"

# Processed (cropped + resized) photos made by preprocess.py, one folder per subset and crop setting
PROCESSED_DIR = "data/processed"

# Trained models, one folder per combination of settings (with the plots of that model)
RUNS_DIR = "runs"


# =============================================================================
# 2. SUBSET: which photos are used (make_subset.py)
# The subset is only a list (CSV): file path, class and split of every photo.
# Changing any setting here makes a NEW subset (new file name); the old one is kept.
# =============================================================================

# How many photos are picked in total (train + val + test), BEFORE the civilian photos are
# swapped for the civilian split (see CIVILIAN_SPLIT_CSV). With the split the subset has 4305.
SUBSET_TOTAL = 4450

# Share of the subset each class gets (adds up to 1).
# Birds/drones ("neither") get less because the dataset has only 770 of them.
CLASS_WEIGHTS = {"military": 1840 / 4450, "civilian": 1840 / 4450, "neither": 770 / 4450}

# Share of the photos in each split (adds up to 1). Also used by split_civilian.py.
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}

# Random seed: the same seed gives exactly the same photos every time, on every computer.
# Used for picking the subset, splitting the civilian photos and shuffling during training.
SEED = 42

# True = skip the "aug_" military photos (they are edited copies of other photos)
EXCLUDE_AUG = True

# The civilian split made by split_civilian.py.
# Why: in the original dataset every civilian photo in val/ and test/ is an exact copy of one in
# train/, so the model would be tested on photos it trained on. This file splits the 1,695
# different civilian photos so each one is in only one split.
# None = pick civilian photos the old way (copies included; only to reproduce old results).
CIVILIAN_SPLIT_CSV = "splits/civilian_split.csv"


# =============================================================================
# 3. CIVILIAN SPLIT (split_civilian.py; only run by hand, its result is CIVILIAN_SPLIT_CSV)
# =============================================================================

# Photos listed in this file are left out of the civilian split (data cleaning).
# None = leave nothing out.
EXCLUSIONS_CSV = "exclusions_draft.csv"


# =============================================================================
# 4. OBJECT DETECTION (detect_objects.py)
# Finds the aircraft / bird / drone in every photo, so it can be cropped around.
# Slow (about 50 minutes for 4,305 photos), so the boxes are saved and reused.
# =============================================================================

# The pretrained detector (Grounding DINO: finds whatever the prompt names).
# Downloaded once from Hugging Face, about 700 MB. Needs `pip install transformers`.
DETECTOR_MODEL = "IDEA-Research/grounding-dino-tiny"

# What the detector looks for: lowercase, each item ending with a period.
# The same prompt is used for every photo; only the box is used, never the detector's label.
DETECTOR_PROMPT = "airplane. helicopter. bird. drone."

# Boxes the detector is less sure about than this (0-1) are ignored.
# If no box is left, the whole photo is used.
DETECTOR_MIN_SCORE = 0.3

# None = detect every photo. A number (e.g. 20) = only the first few, to time it.
DETECTOR_LIMIT = None


# =============================================================================
# 5. PREPROCESSING (preprocess.py)
# Every photo: cut off the bottom strip -> crop around the object -> resize -> save.
# The crop settings are part of the folder name (e.g. subset_4305_8ef39b_cropped_p30_m20),
# so a different crop gets its own folder and its own trained model.
# =============================================================================

# Fraction of the photo's height cut off the bottom (removes the watermark strip).
# Also used by detect_objects.py, so the boxes match the cut photo.
CROP_BOTTOM = 0.04

# True = crop every photo to a square around its aircraft / bird / drone, so the model learns
#        from the object, not from the background (needs the boxes from detect_objects.py).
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


# =============================================================================
# 6. LOADING THE DATA (notebook section 6)
# =============================================================================

# Size (width = height, in pixels) the CNN sees. The files stay PROCESSED_IMAGE_SIZE;
# they are only shrunk in memory while loading. 128 trains about 3x faster than 224.
IMAGE_SIZE = 128

# Photos per batch (the model does one weight update per batch)
BATCH_SIZE = 32

# Helper processes that load photos in parallel. Must stay 0 on a Mac in a notebook
# (helper processes can't use code defined in the notebook: they hang or crash).
NUM_WORKERS = 0


# =============================================================================
# 7. MODEL (notebook section 7)
# Changing these trains a new model (the old one is kept).
# =============================================================================

# Number of filters in each conv block (one number = one block)
CHANNELS = [32, 64, 128, 256]

# Fraction of the features randomly switched off during training (against overfitting)
DROPOUT = 0.3


# =============================================================================
# 8. TRAINING (notebook section 8)
# Changing these trains a new model (the old one is kept).
# =============================================================================

# Step size of each weight update (0.001 is the usual starting value for AdamW).
# Too small = slow; too big = the loss jumps around.
LEARNING_RATE = 1e-3

# L2 regularization: gently pulls the weights toward 0 so the model can't memorize
WEIGHT_DECAY = 5e-4

# The MAXIMUM number of passes over all training photos
EPOCHS = 60

# Early stopping: stop if the val loss hasn't improved for this many epochs in a row
PATIENCE = 20

# How much each bird/drone photo counts in the training loss, compared with the others.
# 2.0 = twice as much (helps when birds/drones are mistaken for military).
NEITHER_LOSS_WEIGHT = 1.0

# Which saved model to load for the ORIGINAL 4450 subset (ignored for any other subset):
# "unweighted_finetuned", "accuracy_finetuned" or "baseline" (= the normal training run)
BUNDLED_CHECKPOINT = "unweighted_finetuned"


# =============================================================================
# 9. PLOTS AND CHECKS: how much the notebook shows. They do NOT change the model.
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
# 10. REBUILD SWITCHES: normally all False.
# Everything is saved and reused. Set one to True (once) to make that step again anyway,
# e.g. after changing the CODE of that step (a code change doesn't change the folder name).
# =============================================================================

FORCE_REBUILD_SUBSET = False    # make the subset CSV again              (make_subset.py)
FORCE_REDETECT = False          # find the object boxes again, ~50 min   (detect_objects.py)
FORCE_REPROCESS = False         # crop + resize the photos again         (preprocess.py)
FORCE_RECOMPUTE_STATS = False   # compute the mean/std of the training photos again (section 6.2)
FORCE_RETRAIN = False           # train again even if this model was already trained (section 8)
