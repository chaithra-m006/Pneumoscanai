import os
import shutil
import random
import pandas as pd
import pydicom
import numpy as np
from PIL import Image

# ============================================================
# PATHS
# ============================================================

RSNA_DIR = r"C:\Users\Asus\Downloads\pneumods\drive-download-20240112T131344Z-002"

IMAGE_DIR = os.path.join(RSNA_DIR, "stage_2_train_images")
LABEL_CSV = os.path.join(RSNA_DIR, "stage_2_train_labels.csv")

OUTPUT_DIR = r"C:\Users\Asus\Downloads\rsna_yolo_clean"

# Split ratios
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

SEED = 42

# ============================================================
# CREATE FOLDERS
# ============================================================

random.seed(SEED)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

# ============================================================
# READ LABELS
# ============================================================

print("Reading RSNA labels...")

df = pd.read_csv(LABEL_CSV)

print(f"Total annotation rows: {len(df)}")
print(f"Unique images: {df['patientId'].nunique()}")

# ============================================================
# CREATE IMAGE-LEVEL INFORMATION
# ============================================================

image_info = []

for patient_id, group in df.groupby("patientId"):

    # Image is positive if at least one Target=1 row exists
    positive = int((group["Target"] == 1).any())

    image_info.append({
        "patientId": patient_id,
        "positive": positive
    })

image_df = pd.DataFrame(image_info)

print("\nImage-level class distribution:")
print(image_df["positive"].value_counts())

# ============================================================
# STRATIFIED SPLIT
# ============================================================

positive_ids = image_df[image_df["positive"] == 1]["patientId"].tolist()
negative_ids = image_df[image_df["positive"] == 0]["patientId"].tolist()

random.shuffle(positive_ids)
random.shuffle(negative_ids)

def split_ids(ids):
    n = len(ids)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    return (
        ids[:train_end],
        ids[train_end:val_end],
        ids[val_end:]
    )

pos_train, pos_val, pos_test = split_ids(positive_ids)
neg_train, neg_val, neg_test = split_ids(negative_ids)

train_ids = pos_train + neg_train
val_ids = pos_val + neg_val
test_ids = pos_test + neg_test

random.shuffle(train_ids)
random.shuffle(val_ids)
random.shuffle(test_ids)

print("\nSplit counts:")
print("Train:", len(train_ids))
print("Validation:", len(val_ids))
print("Test:", len(test_ids))

# ============================================================
# PROCESS DICOM
# ============================================================

def dicom_to_png(dcm_path, png_path):

    ds = pydicom.dcmread(dcm_path)

    image = ds.pixel_array.astype(np.float32)

    # Apply rescale slope/intercept when available
    slope = float(getattr(ds, "RescaleSlope", 1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))

    image = image * slope + intercept

    # MONOCHROME1 images need inversion
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        image = image.max() - image

    # Normalize to 0-255
    image_min = image.min()
    image_max = image.max()

    if image_max > image_min:
        image = (image - image_min) / (image_max - image_min) * 255.0
    else:
        image = np.zeros_like(image)

    image = image.astype(np.uint8)

    Image.fromarray(image).save(png_path)

# ============================================================
# CREATE YOLO LABEL
# ============================================================

def create_yolo_label(patient_id, group, label_path):

    lines = []

    # Only Target=1 rows have bounding boxes
    positive_rows = group[group["Target"] == 1]

    for _, row in positive_rows.iterrows():

        x = float(row["x"])
        y = float(row["y"])
        w = float(row["width"])
        h = float(row["height"])

        # RSNA images are 1024 x 1024
        img_w = 1024.0
        img_h = 1024.0

        # YOLO format:
        # class center_x center_y width height

        center_x = (x + w / 2) / img_w
        center_y = (y + h / 2) / img_h

        norm_w = w / img_w
        norm_h = h / img_h

        lines.append(
            f"0 {center_x:.6f} {center_y:.6f} "
            f"{norm_w:.6f} {norm_h:.6f}"
        )

    # Empty file is valid for a normal image
    with open(label_path, "w") as f:
        f.write("\n".join(lines))

# ============================================================
# PROCESS SPLIT
# ============================================================

def process_split(split_name, ids):

    print(f"\nProcessing {split_name}...")

    id_set = set(ids)

    split_df = df[df["patientId"].isin(id_set)]

    processed = 0
    positive_images = 0

    for patient_id in ids:

        dcm_path = os.path.join(
            IMAGE_DIR,
            patient_id + ".dcm"
        )

        if not os.path.exists(dcm_path):
            print("Missing:", patient_id)
            continue

        png_path = os.path.join(
            OUTPUT_DIR,
            "images",
            split_name,
            patient_id + ".png"
        )

        label_path = os.path.join(
            OUTPUT_DIR,
            "labels",
            split_name,
            patient_id + ".txt"
        )

        # Convert DICOM -> PNG
        dicom_to_png(dcm_path, png_path)

        # Get annotations for this image
        group = split_df[
            split_df["patientId"] == patient_id
        ]

        create_yolo_label(
            patient_id,
            group,
            label_path
        )

        if (group["Target"] == 1).any():
            positive_images += 1

        processed += 1

        if processed % 500 == 0:
            print(f"Processed {processed}/{len(ids)}")

    print(
        f"{split_name}: {processed} images, "
        f"{positive_images} pneumonia images"
    )

# ============================================================
# RUN
# ============================================================

process_split("train", train_ids)
process_split("val", val_ids)
process_split("test", test_ids)

# ============================================================
# CREATE DATA.YAML
# ============================================================

yaml_path = os.path.join(OUTPUT_DIR, "data.yaml")

yaml_content = f"""path: {OUTPUT_DIR.replace(chr(92), "/")}
train: images/train
val: images/val
test: images/test

names:
  0: Pneumonia_Opacity
"""

with open(yaml_path, "w") as f:
    f.write(yaml_content)

print("\n========================================")
print("DATASET CREATION COMPLETE")
print("========================================")
print("Dataset:", OUTPUT_DIR)
print("YAML:", yaml_path)