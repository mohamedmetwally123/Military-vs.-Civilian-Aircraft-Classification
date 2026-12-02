# Military vs. Civilian Aircraft Classification

A CNN, trained from scratch with PyTorch, that sorts aircraft photos into **3 classes**:

| Class | What it is |
|---|---|
| `military` | military aircraft (fighters, bombers, transports, helicopters, UAVs) |
| `civilian` | commercial airliners |
| `neither` | birds and drones in the sky (no aircraft) |

The photos are in this repo (`dataset/`): 4,305 photos picked from the
[Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset](https://huggingface.co/datasets/Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset)
dataset on Hugging Face. Everything runs from one notebook, **`main.ipynb`**, and every setting is in **`config.py`**.

## Authors
- Jarod Chan
- Mohamed Metwally
- Giovanna Sanchirico

## Quick start

```bash
git clone https://github.com/mohamedmetwally123/Military-vs.-Civilian-Aircraft-Classification.git
cd Military-vs.-Civilian-Aircraft-Classification
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `main.ipynb` (VS Code: choose the `.venv` kernel, top right; or run `jupyter notebook`) and click **Run All**.
The photos come with the clone, so there is nothing to download, and the trained model is loaded, not trained again.

### What you need
- **Python 3.9 or newer**
- **About 1.5 GB of free disk space** (the repo with its photos is about 350 MB, plus the Python packages)
- A GPU is optional. On an Apple Silicon Mac the notebook uses the Mac GPU (`mps`) automatically,
  with an NVIDIA GPU it uses `cuda`, otherwise it runs on the CPU (slower, but it works).

## How it works

```
dataset/  (in the repo: the original photos + boxes.csv)
   │  notebook section 4: preprocess.py
   │  cut off the bottom 4% (watermark) → crop a square around the object → resize to 224 x 224
   ▼
processed_data/dataset_cropped_p30_m20/   (made on your computer, not in git)
   │  sections 5-8: load the photos → build the CNN → train it, or load the saved one
   ▼
runs/dataset_cropped_p30_m20__7b42bc/     (the trained model + its plots and results)
   │  sections 9-11: mistakes, Grad-CAM heatmaps, final test
```

What happens when you click **Run All** the first time:

| Section | What it does | Time |
|---|---|---|
| 1. Imports and settings | loads every setting from `config.py` | seconds |
| 2. The dataset | counts the photos in `dataset/` and the boxes in `boxes.csv` | seconds |
| 4. Preprocess | cuts, crops and resizes the 4,305 photos into `processed_data/` | 1-2 minutes |
| 6. Load data | computes the normalization numbers, builds the batches | about a minute |
| 8. Train or load | **loads** the saved model (no training) | seconds |
| 9-11 | mistakes, Grad-CAM heatmaps, test | a few minutes |

Later runs skip the preprocessing, because its result is saved.

## The dataset

```
dataset/
  train/military/  train/civilian/  train/neither/
  val/...          test/...
  boxes.csv        the box around the aircraft / bird / drone in every photo
```

| Split | military | civilian | neither (birds + drones) | total |
|---|---|---|---|---|
| train | 1,472 | 1,355 | 616 | 3,443 |
| val | 184 | 170 | 77 | 431 |
| test | 184 | 170 | 77 | 431 |

- The **folders** decide each photo's split and class. To remove a photo, delete it; to move it, move it.
  After such a change, set `FORCE_REPROCESS = True` and `FORCE_RETRAIN = True` in `config.py`, run the notebook once (it crops the photos again from scratch and trains a new model), then set both back to `False`. The new model replaces the old one in the same `runs/` folder: copy that folder first to keep it.
- The photos are the **originals** (not cropped or resized), so the crop and the image size can still be changed.
- **The civilian photos have their own split.** In the original dataset, every civilian photo in val/ and test/
  is an exact copy of one in train/, so the model would have been tested on photos it trained on. The 1,695
  *different* civilian photos were split again, so no civilian photo is in two splits.
- **`boxes.csv`** was made once with Grounding DINO, a pretrained object detector (about 50 minutes).
  Only the box is used, never the detector's guess of the class. If `boxes.csv` is missing, or you add photos,
  run `python find_boxes.py` (needs `pip install transformers`): it finds the boxes of the photos that don't
  have one yet.

How `dataset/` was built from the full 2.9 GB original (the subset, the civilian split, the boxes) is in
[`tools/README.md`](tools/README.md). You don't need it to use the project.

## Settings: `config.py`

Every setting is in [`config.py`](config.py), each with a short description. **After changing one, run the
notebook's first code cell again** (it reloads the file; no need to restart the kernel).

The ones you are most likely to change:

| Setting | What it does |
|---|---|
| `CROP_TO_OBJECT` | `True` = crop around the aircraft / bird / drone; `False` = use the whole photo |
| `CROP_PADDING`, `MIN_CROP_FRACTION` | how tight the crop is |
| `EPOCHS`, `LEARNING_RATE`, `PATIENCE` | how the CNN trains |
| `NEITHER_LOSS_WEIGHT` | how much each bird/drone photo counts in training (e.g. `2.0` = twice) |
| `IMAGE_SIZE` | the size the CNN sees (128; up to 224, the size of the processed files) |

### Does it train or load the model?
Section 8 turns the data and the training settings into a short code and looks for that folder in `runs/`:

- **Found and finished** → it **loads** the model. Section 8.2 prints `Finished model found: will LOAD it (no training)`.
- **Not found** (different data or settings) → it **trains a new model** in a new folder. Older models are kept.

So `runs/dataset_cropped_p30_m20__7b42bc/` means: the cropped photos (30% padding, at least 20% of the photo),
trained with the settings whose code is `7b42bc` (they are listed in that folder's `config.json`).
Change a setting back, and the old model is loaded again. If you change the **code** without changing a
setting, set `FORCE_RETRAIN = True` once. Unfinished training runs are deleted automatically.

The processed photos work the same way: every crop setting gets its own folder in `processed_data/`
(e.g. `dataset_cropped_p30_m20`, or `dataset` for whole photos).

## Results

Two models, trained with the same settings on the same photos; the only difference is the cropping.

| | Cropped (`runs/dataset_cropped_p30_m20__7b42bc`) | Whole photos (`runs/dataset__b43e0c`) |
|---|---|---|
| Best val accuracy | 88.6% | 87.0% |
| **Test accuracy** | **91.2%** (393 of 431) | 84.9% (366 of 431) |
| Civilian wrong | 10 of 170 (all called military) | 11 of 170 |
| Military wrong | 20 of 184 (13 called neither, 7 civilian) | 26 of 184 |
| Birds/drones wrong | 8 of 77 (all called military) | 28 of 77 |
| Birds right | 34 of 38 | 23 of 38 |
| Drones right | 35 of 39 | 26 of 39 |

Cropping around the object mostly helped the birds and drones: without it the model often judged them by
the sky and background around them. Each folder in `runs/` has the learning curves, the val and test
confusion matrices, and `test_results.json`; the Grad-CAM pictures are saved to `gradcam/` when you run
section 10 (they are not in git).

### Correctness checks
With the default `config.py`, Run All should show:

| Check | Expected result |
|---|---|
| Section 2: photo counts | train 1,472 / 1,355 / 616, val and test 184 / 170 / 77 (military / civilian / neither); 4,305 boxes |
| Section 8.2 | `Finished model found: will LOAD it (no training)` for `runs/dataset_cropped_p30_m20__7b42bc` |
| Section 11: test | 393 of 431 correct (91.2%); confusion-matrix diagonal 160 civilian, 164 military, 69 `neither`; 34 of 38 birds and 35 of 39 drones labeled `neither` |

The core algorithm in sections 6-8 batches the preprocessed RGB photos, extracts features with four
convolutional blocks, and produces three class scores; cross-entropy and backpropagation update the CNN.

## Team progress

### Contributions

| Member | Repository record |
|---|---|
| Mohamed Metwally | Added dataset sampling and preprocessing, the notebook's data loading and CNN training, bundled checkpoints, and setup instructions. |
| Jarod Chan | Added the model evaluation sections to the notebook. |
| Giovanna Sanchirico | Tested and fine-tuned the classifier, verified the default checkpoint, and documented the test results and team progress. |

### What remains

- Review the military-versus-`neither` mistakes (13 military photos called `neither` with cropping) with the
  Grad-CAM pictures, and collect more varied bird and drone photos.
- Decide on data cleaning: a review flagged 376 military and bird/drone photos that aren't real photos of their
  class (posters, satellite views, toys, ...); none were removed yet (see `tools/cleaning/`).
- Evaluate the final model on a fresh labeled photo set.

### Challenges encountered

- **The model learned backgrounds.** Grad-CAM showed it often looked at the sky or the scene instead of the
  aircraft. Cropping around the object (found with a pretrained detector) raised bird and drone accuracy from
  49 of 77 to 69 of 77.
- **Copies between the splits.** The original dataset's civilian val and test photos are copies of train photos,
  which made earlier civilian scores (and the old 89.7% test accuracy) look better than they were. The civilian
  photos were split again.
- **Few bird and drone photos.** The training set has 616 `neither` photos and about 1,400 in each aircraft class.
- **Large airliners barely change when cropped**, so the background still affects the civilian mistakes.

## Good to know
- **Cells marked `DEMO ONLY` or `CHECK ONLY`** only show what is happening. They are safe to skip.
- `Summary.txt` is the team's earlier progress summary (about the old subset and its 89.7% model).

## Troubleshooting
| Problem | Fix |
|---|---|
| `NameError: name '...' is not defined` | A cell depends on an earlier one. Click **Run All** (or run the cells from the top). |
| Section 8 says `will TRAIN` instead of `will LOAD` | Your settings differ from the saved model's. Check `config.py` against the folder's `config.json`. |
| A changed setting has no effect | Run the notebook's first code cell again (it reloads `config.py`). |
| `dataset/boxes.csv is missing` | Run `python find_boxes.py` (needs `pip install transformers`), or set `CROP_TO_OBJECT = False`. |
| Notebook can't find `torch` | The notebook is using the wrong Python. Select the `.venv` kernel. |

## Project files
| File / folder | What it is |
|---|---|
| `main.ipynb` | the whole project: preprocessing, data loading, the CNN, training, evaluation |
| `config.py` | every setting, with a description |
| `preprocess.py` | cuts, crops and resizes the photos in `dataset/` |
| `find_boxes.py` | finds the object boxes for photos that don't have one (only if needed) |
| `dataset/` | the 4,305 original photos in `<split>/<class>/` folders, plus `boxes.csv` |
| `runs/` | the trained models (`best.pt`), their settings, history, plots and test results |
| `processed_data/` | made by section 4 from `dataset/`. Not in git |
| `tools/` | how `dataset/` was made from the original dataset (not needed to use the project) |
| `requirements.txt` | the Python packages to install |
| `Summary.txt` | earlier progress summary |
