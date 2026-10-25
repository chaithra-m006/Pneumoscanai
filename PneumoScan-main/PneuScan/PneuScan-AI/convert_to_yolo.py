import os
import shutil
import random
import numpy as np
import pandas as pd
import pydicom
from PIL import Image
from sklearn.model_selection import train_test_split

# =========================
# SETTINGS
# =========================

CSV_FILE = "stage_2_train_labels.csv"
DICOM_DIR = "stage_2_train_images"
OUTPUT_DIR = "dataset"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

# =========================
# CREATE FOLDERS
# =========================

folders = [
    f"{OUTPUT_DIR}/images/train",
    f"{OUTPUT_DIR}/images/val",
    f"{OUTPUT_DIR}/labels/train",
    f"{OUTPUT_DIR}/labels/val",
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# =========================
# LOAD CSV
# =========================

print("Loading CSV...")

df = pd.read_csv(CSV_FILE)

print("Total annotation rows:", len(df))

# =========================
# FIND UNIQUE PATIENTS
# =========================

patient_ids = df["patientId"].unique()

print("Unique X-ray images:", len(patient_ids))

# Determine whether each image contains pneumonia
patient_target = (
    df.groupby("patientId")["Target"]
    .max()
    .reset_index()
)

# =========================
# TRAIN / VALIDATION SPLIT
# =========================

train_ids, val_ids = train_test_split(
    patient_target["patientId"],
    test_size=1 - TRAIN_RATIO,
    random_state=RANDOM_SEED,
    stratify=patient_target["Target"]
)

train_ids = set(train_ids)
val_ids = set(val_ids)

print("Training images:", len(train_ids))
print("Validation images:", len(val_ids))

# =========================
# CONVERT DICOM TO JPG
# =========================

def convert_dicom_to_jpg(dicom_path, jpg_path):

    ds = pydicom.dcmread(dicom_path)

    image = ds.pixel_array.astype(np.float32)

    # Handle MONOCHROME1 images
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        image = np.max(image) - image

    # Normalize image to 0-255
    min_value = np.min(image)
    max_value = np.max(image)

    if max_value > min_value:
        image = (image - min_value) / (max_value - min_value)
    else:
        image = np.zeros_like(image)

    image = (image * 255).astype(np.uint8)

    Image.fromarray(image).save(
        jpg_path,
        format="JPEG",
        quality=95
    )

# =========================
# CREATE YOLO LABEL
# =========================

def create_yolo_label(rows, label_path, image_width, image_height):

    labels = []

    for _, row in rows.iterrows():

        # Target = 0 means no pneumonia
        if int(row["Target"]) == 0:
            continue

        x = float(row["x"])
        y = float(row["y"])
        width = float(row["width"])
        height = float(row["height"])

        # Convert to YOLO format
        x_center = (x + width / 2) / image_width
        y_center = (y + height / 2) / image_height

        normalized_width = width / image_width
        normalized_height = height / image_height

        labels.append(
            f"0 {x_center:.6f} {y_center:.6f} "
            f"{normalized_width:.6f} {normalized_height:.6f}"
        )

    with open(label_path, "w") as f:
        f.write("\n".join(labels))

# =========================
# PROCESS DATASET
# =========================

print("\nStarting conversion...")
print("This can take some time because there are 26,684 images.")
print()

processed = 0
missing = 0

random.seed(RANDOM_SEED)

for patient_id in patient_ids:

    dicom_path = os.path.join(
        DICOM_DIR,
        patient_id + ".dcm"
    )

    if not os.path.exists(dicom_path):
        missing += 1
        continue

    # Decide train or validation
    if patient_id in train_ids:
        split = "train"
    else:
        split = "val"

    jpg_path = os.path.join(
        OUTPUT_DIR,
        "images",
        split,
        patient_id + ".jpg"
    )

    label_path = os.path.join(
        OUTPUT_DIR,
        "labels",
        split,
        patient_id + ".txt"
    )

    try:

        # Read DICOM
        ds = pydicom.dcmread(dicom_path)

        image = ds.pixel_array.astype(np.float32)

        # Handle MONOCHROME1
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            image = np.max(image) - image

        # Normalize
        min_value = np.min(image)
        max_value = np.max(image)

        if max_value > min_value:
            image = (image - min_value) / (max_value - min_value)
        else:
            image = np.zeros_like(image)

        image = (image * 255).astype(np.uint8)

        height, width = image.shape[:2]

        # Save JPG
        Image.fromarray(image).save(
            jpg_path,
            format="JPEG",
            quality=95
        )

        # Get all annotations for this image
        rows = df[df["patientId"] == patient_id]

        # Create YOLO label
        create_yolo_label(
            rows,
            label_path,
            width,
            height
        )

        processed += 1

        # Progress
        if processed % 100 == 0:
            print(
                f"Processed: {processed}/{len(patient_ids)}"
            )

    except Exception as e:

        print(
            f"Error processing {patient_id}: {e}"
        )

# =========================
# CREATE data.yaml
# =========================

yaml_content = """path: dataset
train: images/train
val: images/val

names:
  0: pneumonia
"""

with open(
    os.path.join(OUTPUT_DIR, "data.yaml"),
    "w"
) as f:
    f.write(yaml_content)

# =========================
# FINAL RESULT
# =========================

print("\n===================================")
print("CONVERSION COMPLETED!")
print("===================================")

print("Processed:", processed)
print("Missing:", missing)

print("\nYOLO dataset created at:")
print(os.path.abspath(OUTPUT_DIR))

print("\nTraining folder:")
print("dataset/images/train")

print("\nValidation folder:")
print("dataset/images/val")

print("\nYOLO configuration:")
print("dataset/data.yaml")

print("\nDONE!")