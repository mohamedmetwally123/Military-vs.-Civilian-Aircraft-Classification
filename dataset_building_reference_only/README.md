# dataset_building_reference_only/: how `dataset/` was made

> **Not used when you run the project.** Nothing in `main.ipynb`, `config.py` or `preprocess.py` uses this folder.
> It is kept only as a record of how `dataset/` was built, so the dataset can be explained and rebuilt.

The notebook only uses `dataset/`,
which is already in the repo. These scripts show (and can repeat) how `dataset/` was built from the
original Hugging Face dataset, which is useful for the report or for building a different dataset.

## The result: `dataset/`

The scripts below made the **first version** of `dataset/`: 4,305 original photos. After that, the dataset was changed **by hand**,
not with these scripts (see "Experimental design" in the main README):
1. an **eye cleanup** with the rules in `cleaning/DATA_CLEANING_RULES.md`, and extra bird and drone photos from outside the original dataset;
2. a **stricter cleanup and military rebalance**: military refilled to 2,000 photos of one large aircraft each, and only one photo kept per
   bird burst and per video. The boxes of new photos were added with `find_boxes.py` in the project folder.

The current `dataset/` has 4,693 original photos (unchanged: not cropped, not resized), sorted into folders:

```
dataset/
  train/military/  train/civilian/  train/neither/
  val/...          test/...
  boxes.csv        the box around the aircraft / bird / drone in every photo
```

| Split | military | civilian | neither (birds + drones) | total |
|---|---|---|---|---|
| train | 1,600 | 1,355 | 798 | 3,753 |
| val | 200 | 170 | 100 | 470 |
| test | 200 | 170 | 100 | 470 |

(The first version, made by the scripts: train 1,472 / 1,355 / 616, val and test 184 / 170 / 77.)

The **folders** decide each photo's split and class. `boxes.csv` finds each photo's box by its file name
(every file name is unique), so moving a photo to another folder keeps its box.

`boxes.csv` columns:

| Column | Meaning |
|---|---|
| `filename` | the photo's file name |
| `width`, `height` | the photo's size after the bottom 4% (watermark strip) is cut off: the box is measured on that |
| `x0`, `y0`, `x1`, `y1` | the box: left, top, right, bottom, in pixels |
| `score` | how sure the detector was (0-1) |
| `fallback` | `True` if nothing was found: the box is then the whole photo (10 photos) |

To add boxes for photos added to `dataset/` later (or to remake a missing `boxes.csv`), use
`find_boxes.py` in the **project folder**, not `detect_objects.py`: it works directly on `dataset/` and
only does the photos that don't have a box yet.

## How it was made (in this order)

All commands are run from the **project folder**, e.g. `python dataset_building_reference_only/make_subset.py`.
Each script's settings are at its top.

| Step | Script | What it does | Output | Time |
|---|---|---|---|---|
| 1 | `download_original.py` | downloads the original dataset (about 18,000 military + 1,695 civilian + 770 bird/drone photos) from [Hugging Face](https://huggingface.co/datasets/Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset) and unzips it | `data/raw/dataset/` (2.8 GB) | 10-30 min |
| 2 | `split_civilian.py` | makes a new train/val/test split for the civilian photos (see below) | `dataset_building_reference_only/civilian_split.csv` | seconds |
| 3 | `make_subset.py` | picks the photos: 1,840 military and 770 birds/drones at random (seed 42), keeping the dataset's own split; then adds the 1,695 civilian photos with the split from step 2 | `data/subsets/subset_4305_8ef39b.csv` (a list: path, class, split) | seconds |
| 4 | `detect_objects.py` | finds the aircraft / bird / drone in every photo of the subset with Grounding DINO | `data/boxes/subset_4305_8ef39b.csv` | ~50 min on a Mac GPU |
| 5 | `build_dataset.py` | copies the photos, unchanged, to `dataset/<split>/<class>/` and writes `dataset/boxes.csv` | `dataset/` | ~1 min |

Steps 1 and 4 need extra packages: `pip install -r dataset_building_reference_only/requirements.txt`.

### Labels: from the file names

The original dataset doesn't sort photos by class; `make_subset.py` labels them by file name:

| File name starts with | Class |
|---|---|
| `bg_commercial` | civilian |
| `bg_birds`, `bg_drones` | neither |
| `bg_train`, `bg_test` (satellite photos of airports) | not used |
| `aug_` (edited copies of other photos) | not used |
| anything else | military |

### Why the civilian photos have their own split

In the original dataset, **every civilian photo in val/ and test/ is an exact copy of a photo in train/**
(the same file name and the same bytes). So there are only 1,695 different civilian photos. With the
dataset's own split, the model would be validated and tested on civilian photos it trained on, which
made the civilian scores (and the overall score) look better than they are.

`split_civilian.py` splits the 1,695 different photos 80/10/10 (seed 42) and checks that no photo, and no
near-identical photo, is in two splits.

### How the boxes are found

[Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) is a pretrained detector that finds
whatever a text prompt names. Every photo gets the same prompt, `airplane. helicopter. bird. drone.`, and the
box it is most sure about is kept. **Only the box is used, never the detector's guess of what the object is**:
the class always comes from the folder. `preprocess.py` (in the project folder) then crops a square around
the box, with some room around it.

## Settings that must match

| Setting | Here | In the project |
|---|---|---|
| bottom strip cut off before detecting: `CROP_BOTTOM = 0.04` | `detect_objects.py` | `config.py` (`preprocess.py` cuts the same strip, so the boxes line up) |

## `cleaning/`: the data-cleaning rules

`cleaning/DATA_CLEANING_RULES.md` lists the rules for removing photos that aren't real photos of their class
(posters, satellite views, toys, wrong labels, duplicates, ...). They were written **before** the review and were
used for the eye cleanup of `dataset/`. `cleaning/exclusions_draft.csv` is the first draft of that review on the
4,305-photo version (376 military and bird/drone photos flagged); the photos were then reviewed again by hand,
and the removals are already applied in `dataset/`.
