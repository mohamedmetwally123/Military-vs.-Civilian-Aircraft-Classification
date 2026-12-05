# Military vs. Civilian Aircraft Classification

A CNN, trained from scratch with PyTorch, that sorts aircraft photos into **3 classes**:

| Class | What it is |
|---|---|
| `military` | military aircraft (fighters, bombers, transports, helicopters, UAVs) |
| `civilian` | commercial airliners |
| `neither` | birds and drones in the sky (no aircraft) |

The photos are in this repo (`dataset/`): 4,693 photos, most of them picked from the
[Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset](https://huggingface.co/datasets/Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset)
dataset on Hugging Face. Everything runs from one notebook, **`main.ipynb`**, and every setting is in **`config.py`**.

**Result:** the CNN gets **93.0%** of the test photos right (437 of 470). The two baselines get less: a logistic regression
on the raw pixels gets 71.3%, and always guessing the most common class gets 42.6%.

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
- **About 2.5 GB of free disk space** (the clone with its photos and models is about 2 GB, plus the Python packages)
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
runs/dataset_cropped_p30_m20__726a04/     (the trained model + its plots and results)
   │  sections 9-11: mistakes, Grad-CAM heatmaps, final test
   │  section 12: the baseline (logistic regression), compared with the CNN on the same test photos
   ▼
runs/baseline_logistic_regression/        (the baseline's results and plots)
```

**The algorithm.** The CNN (section 7) has four convolutional blocks (3 x 3 convolution → batch normalization → ReLU →
2 x 2 max pooling, with 32, 64, 128 and 256 filters), then global average pooling, dropout and one linear layer that gives
the 3 class scores. It sees each photo at 128 x 128. It is trained with cross-entropy loss and backpropagation (AdamW),
with random flips, rotations, crops and color changes on the training photos, and the epoch with the lowest validation
loss is kept (early stopping).

What happens when you click **Run All** the first time:

| Section | What it does | Time |
|---|---|---|
| 1. Imports and settings | loads every setting from `config.py` | seconds |
| 2. The dataset | counts the photos in `dataset/` and the boxes in `boxes.csv` | seconds |
| 4. Preprocess | cuts, crops and resizes the 4,693 photos into `processed_data/` | 1-2 minutes |
| 6. Load data | computes the normalization numbers, builds the batches | about a minute |
| 8. Train or load | **loads** the saved model (no training) | seconds |
| 9-11 | mistakes, Grad-CAM heatmaps, final test | a few minutes |
| 12. Baseline | trains the logistic regression (5 values of `C`) and compares it with the CNN | about a minute |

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
| train | 1,600 | 1,355 | 798 | 3,753 |
| val | 200 | 170 | 100 | 470 |
| test | 200 | 170 | 100 | 470 |
| **total** | **2,000** | **1,695** | **998** | **4,693** |

- The **folders** decide each photo's split and class. To remove a photo, delete it; to move it, move it.
  After such a change, set `FORCE_REPROCESS = True` and `FORCE_RETRAIN = True` in `config.py`, run the notebook once (it crops the photos again from scratch and trains a new model), then set both back to `False`. The new model replaces the old one in the same `runs/` folder: copy that folder first to keep it.
- The photos are the **originals** (not cropped or resized), so the crop and the image size can still be changed.
- **The civilian photos have their own split.** In the original dataset, every civilian photo in val/ and test/
  is an exact copy of one in train/, so the model would have been tested on photos it trained on. The 1,695
  *different* civilian photos were split again, so no civilian photo is in two splits.
- **The photos were cleaned by eye** with the rules in [`tools/cleaning/DATA_CLEANING_RULES.md`](tools/cleaning/DATA_CLEANING_RULES.md),
  written before the review: no posters, drawings, satellite views, toys or wrong labels. Military photos were kept only if they show
  one large aircraft (no people, text, parachutes or far-away shots), then refilled to 2,000 and checked for copies across the splits.
  For birds and drones, only one photo of each bird burst and video was kept, so near-identical frames can't end up in train and test.
  Extra licensed drone photos were added to `neither`.
- **`boxes.csv`** was made once with Grounding DINO, a pretrained object detector (about 50 minutes).
  Only the box is used, never the detector's guess of the class. If `boxes.csv` is missing, or you add photos,
  run `python find_boxes.py` (needs `pip install transformers`): it finds the boxes of the photos that don't
  have one yet.

How `dataset/` was first built from the full 2.9 GB original (the subset, the civilian split, the boxes) is in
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
| `BASELINE_IMAGE_SIZE`, `BASELINE_C_VALUES` | the baseline's photo size (32) and the regularization strengths it tries |

### Does it train or load the model?
Section 8 turns the data and the training settings into a short code and looks for that folder in `runs/`:

- **Found and finished** → it **loads** the model. Section 8.2 prints `Finished model found: will LOAD it (no training)`.
- **Not found** (different settings) → it **trains a new model** in a new folder. Older models are kept.

So `runs/dataset_cropped_p30_m20__726a04/` means: the cropped photos (30% padding, at least 20% of the photo),
trained with the settings whose code is `726a04` (they are listed in that folder's `config.json`).
Change a setting back, and the old model is loaded again. The code doesn't include the photos themselves, so after
changing the photos (or the code) without changing a setting, set `FORCE_RETRAIN = True` once.
Unfinished training runs are deleted automatically.

The processed photos work the same way: every crop setting gets its own folder in `processed_data/`
(e.g. `dataset_cropped_p30_m20`, or `dataset` for whole photos).

## Results

All numbers are on the **470 test photos**, which were not used for training or for choosing the epoch.

### Baselines: what the CNN is compared with (notebook section 12)

To show that the CNN is worth it, we compare it with **two baseline models**: simpler approaches to the same problem,
trained and tested on the **same cropped photos** and the **same train / val / test split**.

| | Model | How it decides | Why it is a baseline |
|---|---|---|---|
| **Baseline 1** | **Most common class** | always answers `military`, the most common class in the training photos; it never looks at the photo | the score with **no learning at all**: any real model has to beat it |
| **Baseline 2** | **Logistic regression on raw pixels** | shrinks each photo to 32 x 32, flattens it into 3,072 numbers (pixels x 3 colors), and learns one weight per number per class; the class with the highest weighted sum wins | a simple, established classifier **without convolutions**: it shows how far you get from the raw pixels alone |
| **Our model** | **CNN** (`runs/dataset_cropped_p30_m20__726a04`) | four convolutional blocks learn its own features (edges → shapes → parts), then one linear layer gives the class scores | the AI agent of this project |

The logistic regression's one setting, its regularization strength `C`, was chosen on val (`C = 0.001`), like the CNN's best epoch;
the test photos were used once.

**Test results (470 photos):**

| Model | Test accuracy | Macro F1 | civilian recall | military recall | neither recall |
|---|---|---|---|---|---|
| Baseline 1: most common class (always `military`) | 42.6% (200 of 470) | 0.199 | 0% | 100% | 0% |
| Baseline 2: logistic regression on raw pixels | 71.3% (335 of 470) | 0.681 | 83.5% | 74.0% | 45.0% |
| **Our model: CNN** | **93.0% (437 of 470)** | **0.929** | **92.9%** | **94.5%** | **90.0%** |

- **Both baselines are clearly beaten.** The logistic regression learns something (71.3% vs. 42.6% for no learning), and the CNN
  fixes most of its mistakes: 33 wrong instead of 135. Only 19 test photos are right for the logistic regression and wrong for the CNN.
- **The biggest gap is birds and drones** (90% vs. 45%): the logistic regression calls about half of them `military`. A bird and a jet are
  both a small dark shape in a sky, and the logistic regression can only use fixed pixel positions and colors, not shapes.
- **Why the CNN wins:** its last layer is the same kind of linear classifier as the logistic regression. The difference is what goes
  into it: 256 features the convolutions learned, instead of raw pixels. So the gain comes from the convolutional feature extractor.

CNN per class (section 11):

| | precision | recall | F1 | test photos |
|---|---|---|---|---|
| civilian | 0.969 | 0.929 | 0.949 | 170 |
| military | 0.896 | 0.945 | 0.920 | 200 |
| neither | 0.938 | 0.900 | 0.918 | 100 |

Its mistakes: 12 civilian called military, 5 military called civilian, 6 military called `neither`,
and 10 birds/drones called military.

### Experimental design: how we got to the final model

The model was improved in four steps. Each step fixed the biggest problem of the step before.

> **About the first three models (`runs/archive/`):** they were trained on earlier versions of the dataset. The photos in `dataset/`
> have changed since (photos added, removed and re-split), so these three models **can't be reproduced from this repo's current data**.
> We kept them, with their saved results and plots, for comparison: they are the evidence for why the dataset had to be cleaned and
> rebalanced. Because each step changed the photos, their test sets differ too, so compare them per class, not as exact rivals.
> Only the final model (step 4) and the runs in "Checks on the final dataset" below use the current `dataset/`.

**Step 1: the original split, whole photos** (`runs/archive/original_split`): **84.9%** test (366 of 431).

| test | civilian | military | neither |
|---|---|---|---|
| right | 159 of 170 (94%) | 158 of 184 (86%) | 49 of 77 (64%) |
| main mistake | 11 called military | 19 called `neither` | 28 called military |

Grad-CAM (section 10.3) showed the problem: the model had **memorized the scenes** and looked at the sky, the runway and the
background instead of the aircraft. Birds and drones were the worst class, because their backgrounds look like the military photos'.

**Step 2: crop around the object** (`runs/archive/original_split_cropped`): **91.2%** test (393 of 431). Same photos, but each one
cropped to a square around the aircraft, bird or drone (box from a pretrained detector), so the scene is mostly gone.

| test | civilian | military | neither |
|---|---|---|---|
| right | 160 of 170 (94%) | 164 of 184 (89%) | 69 of 77 (90%) |
| main mistake | 10 called military | 13 called `neither` | 8 called military |

Much better, especially for birds and drones (49 → 69 of 77). But the `neither` score **varied a lot between val and test**:
60 of 77 (78%) on val vs. 69 of 77 (90%) on test. With only 77 photos per split, a handful of photos moved the score by 12 points,
so we couldn't trust it.

**Step 3: more `neither` photos and an eye cleanup** (`runs/archive/after_eye_cleanup`): **88.5%** test (422 of 477).
We added bird and drone photos from outside the original dataset (including licensed drone photos), and reviewed the photos
by eye with the rules in [`tools/cleaning/DATA_CLEANING_RULES.md`](tools/cleaning/DATA_CLEANING_RULES.md) (no posters, drawings, toys or wrong labels).

| test | civilian | military | neither |
|---|---|---|---|
| right | 160 of 170 (94%) | 132 of 164 (80%) | 130 of 143 (91%) |
| main mistake | 10 called military | 26 called `neither` | 13 called military |

Civilian and `neither` were now good, with more `neither` test photos to measure them on. But **military dropped to 80%**:
26 military aircraft were called `neither`, the most dangerous mistake (a real aircraft ignored).

**Step 4: 2,000 military photos and a stricter cleanup.**
We needed high accuracy on military, so we raised the military photos to 2,000 (1,600 / 200 / 200) and cleaned more rigorously:
we removed satellite images, aircraft that are far away or tiny, and photos with people, text or parachutes, and kept only photos of
one large aircraft, so the model learns the aircraft and stops learning the scenes. For birds and drones we kept one photo per burst
and per video, so near-identical frames can't be in both train and test.

Trained with the same learning rate as before (0.001, 100 epochs; `runs/dataset_cropped_p30_m20__97a9a4`), it reached **91.5%** test
(430 of 470), but the **validation loss was very bouncy**: it jumped up and down from epoch to epoch, and early stopping ended the
training at epoch 64 (best epoch 44) while the learning rate was still high. So we made the learning rate smaller: **0.0005**.

**The final model** (`runs/dataset_cropped_p30_m20__726a04`, learning rate 0.0005): **93.0%** test (437 of 470), best epoch 72.

| test | civilian | military | neither |
|---|---|---|---|
| right | 158 of 170 (93%) | 189 of 200 (94.5%) | 90 of 100 (90%) |
| main mistake | 12 called military | 6 called `neither` | 10 called military |

With the smaller learning rate the validation loss still moves early on, but it settles once the cosine schedule has lowered the
learning rate further (around epoch 70), and the best epoch comes after that. Compared with step 3, military went from 80% to 94.5%,
and military photos called `neither` dropped from 26 to 6, while civilian and `neither` stayed at about 90% or higher.

**Checks on the final dataset** (same photos and test set, one setting changed at a time):

| Run folder | Photos | Learning rate | Best val accuracy | Test accuracy |
|---|---|---|---|---|
| `dataset__48c20c` | whole | 1e-3 | 92.1% | 89.4% (420 of 470) |
| `dataset_cropped_p30_m20__97a9a4` | cropped | 1e-3 | 91.3% | 91.5% (430 of 470) |
| **`dataset_cropped_p30_m20__726a04`** (final) | cropped | 5e-4 | 91.5% | **93.0% (437 of 470)** |

- **Cropping still helps on the clean data:** 89.4% → 91.5% (`neither` 86 → 90 of 100, military 176 → 182 of 200).
- **The smaller learning rate:** 91.5% → 93.0%, mostly fewer military photos called `neither` (13 → 6).

Each folder in `runs/` has the learning curves, the val and test confusion matrices, and `test_results.json`;
`runs/baseline_logistic_regression/` has the baseline's results, its confusion matrix next to the CNN's, and its weights drawn as pictures.
The Grad-CAM pictures are saved to `gradcam/` when you run section 10 (they are not in git).

### Correctness checks
With the default `config.py`, Run All should show:

| Check | Expected result |
|---|---|
| Section 2: photo counts | train 1,600 / 1,355 / 798, val and test 200 / 170 / 100 (military / civilian / neither); 4,693 boxes. (On a Mac, a hidden `.DS_Store` file can add 1 to a count.) |
| Section 8.2 | `Finished model found: will LOAD it (no training)` for `runs/dataset_cropped_p30_m20__726a04` |
| Section 11: test | 437 of 470 correct (93.0%); confusion-matrix diagonal 158 civilian, 189 military, 90 `neither` |
| Section 12: baseline | chosen `C = 0.001` (val 67.2%); test 71.3% for logistic regression, 42.6% for the majority class |

## Limitations and failure cases

- **Birds and drones vs. military is still the main mistake.** 10 of the 100 `neither` test photos are called military, and 6 military
  photos are called `neither`. Small, dark shapes against the sky (a distant jet, a bird, a quadcopter) look alike. The baseline has the
  same weakness, much worse (48% of birds and drones called military).
- **Civilian photos called military** (12 of 170). A large airliner fills the whole crop, so cropping removes little background,
  and some military transports and tankers are built on airliner designs.
- **The model depends on the crop.** It is trained and tested on photos cropped around the object by a pretrained detector
  (Grounding DINO). On a new photo, the detector has to run first; if it misses the object or boxes the wrong thing, the CNN gets a bad crop.
- **The test set was used more than once.** Several runs (cropping, learning rate) were compared on the same test photos, so 93.0% may be
  slightly optimistic. A fresh, labeled set of photos would give the most honest score.
- **One source of photos.** Most photos come from one Hugging Face dataset of mostly clear, daytime, web photos. Night, infrared,
  heavy weather, motion blur or a different camera were not tested.
- **The bird/drone breakdown in section 11 is incomplete.** It finds birds and drones by their file names (`bg_birds`, `bg_drones`),
  which covers 51 of the 100 `neither` test photos; the photos added later have other names. The overall `neither` score (90 of 100) covers all of them.
- **Tactical meaning.** A military aircraft called `neither` (6 of 200) is the most dangerous mistake: a real aircraft would be ignored.
  A bird called military (10 of 100) is a false alarm. The model should support a human operator, not replace one.

## Challenges encountered

- **The model learned scenes, not aircraft** (step 1 above). Cropping around the object fixed most of it.
- **Copies between the splits.** The original dataset's civilian val and test photos are copies of train photos,
  which made early civilian scores (and an early 89.7% test accuracy) look better than they were. The civilian
  photos were split again; bird bursts and video frames were deduplicated the same way.
- **Few and noisy `neither` photos.** With 77 per split, the `neither` score jumped between val and test (step 2), so photos
  were added from outside the original dataset.
- **Messy military photos.** Satellite views, far-away aircraft and photos of people taught the model scenes; the military photos
  had to be reviewed by eye and refilled to 2,000 (step 4).
- **Large airliners barely change when cropped**, so the background still affects the civilian mistakes.

## Team contributions

| Member | Repository record |
|---|---|
| Mohamed Metwally | Dataset sampling, the civilian re-split, object cropping and preprocessing, the notebook's data loading, CNN and training, the military rebalancing, the logistic-regression baseline, and the setup instructions. |
| Jarod Chan | The model evaluation sections of the notebook (mistakes by type, filters, feature maps, Grad-CAM, confusion matrix with precision, recall and F1). |
| Giovanna Sanchirico | Tested and fine-tuned the classifier, reviewed and cleaned the photos, added the extra bird and licensed drone photos, and documented the test results and team progress. |

## Good to know
- **Cells marked `DEMO ONLY` or `CHECK ONLY`** only show what is happening. They are safe to skip.
- `Summary.txt` is the team's **earlier** progress summary (about an older dataset and its 89.7% model); the numbers in this README are the current ones.

## Troubleshooting
| Problem | Fix |
|---|---|
| `NameError: name '...' is not defined` | A cell depends on an earlier one. Click **Run All** (or run the cells from the top). Section 12 needs section 11's results. |
| Section 8 says `will TRAIN` instead of `will LOAD` | Your settings differ from the saved model's. Check `config.py` against the folder's `config.json`. |
| A changed setting has no effect | Run the notebook's first code cell again (it reloads `config.py`). |
| `dataset/boxes.csv is missing` | Run `python find_boxes.py` (needs `pip install transformers`), or set `CROP_TO_OBJECT = False`. |
| Notebook can't find `torch` | The notebook is using the wrong Python. Select the `.venv` kernel. |

## Project files
| File / folder | What it is |
|---|---|
| `main.ipynb` | the whole project: preprocessing, data loading, the CNN, training, evaluation, baseline |
| `config.py` | every setting, with a description |
| `preprocess.py` | cuts, crops and resizes the photos in `dataset/` |
| `find_boxes.py` | finds the object boxes for photos that don't have one (only if needed) |
| `dataset/` | the 4,693 original photos in `<split>/<class>/` folders, plus `boxes.csv` |
| `runs/` | the trained models (`best.pt`), their settings, history, plots and test results; `baseline_logistic_regression/` has the baseline's, `archive/` the models on earlier versions of the dataset |
| `processed_data/` | made by section 4 from `dataset/`. Not in git |
| `tools/` | how `dataset/` was made from the original dataset, and the data-cleaning rules (not needed to use the project) |
| `requirements.txt` | the Python packages to install |
| `Summary.txt` | earlier progress summary (outdated numbers) |
