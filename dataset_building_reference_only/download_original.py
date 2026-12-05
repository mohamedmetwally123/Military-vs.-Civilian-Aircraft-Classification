"""
dataset_building_reference_only/download_original.py

Downloads the full original dataset from Hugging Face (about 2.9 GB) and unzips it
to data/raw/dataset/. Only needed to REBUILD dataset/ (see dataset_building_reference_only/README.md).

Usage (from the project folder; needs: pip install -r dataset_building_reference_only/requirements.txt):
    python dataset_building_reference_only/download_original.py
"""

import os
import zipfile

from huggingface_hub import hf_hub_download

# The Hugging Face dataset the photos come from
HF_REPO = "Ahnuf/Military_Aircraft_Detection_Classification_Image_Dataset"

# The zip file inside that dataset (about 2.9 GB)
ZIP_NAME = "dataset.zip"

# Where the zip file is downloaded to, and where it is unzipped to
DOWNLOAD_DIR = "data/raw"
RAW_DIR = "data/raw/dataset"

SPLITS = ["train", "val", "test"]


def download_original():
    # Already unzipped: nothing to do
    if all(os.path.isdir(os.path.join(RAW_DIR, split)) for split in SPLITS):
        print(f"Already downloaded and unzipped: {RAW_DIR}")
        return

    zip_path = os.path.join(DOWNLOAD_DIR, ZIP_NAME)
    if not os.path.exists(zip_path):
        print(f"Downloading {ZIP_NAME} (about 2.9 GB) - this can take a while...")
        hf_hub_download(repo_id=HF_REPO, filename=ZIP_NAME, repo_type="dataset", local_dir=DOWNLOAD_DIR)

    print(f"Unzipping {zip_path} into {RAW_DIR} ...")
    with zipfile.ZipFile(zip_path) as zip_file:
        zip_file.extractall(RAW_DIR)

    for split in SPLITS:
        print(f"  {split:5}: {len(os.listdir(os.path.join(RAW_DIR, split)))} files (photos + .txt label files)")


if __name__ == "__main__":
    download_original()
