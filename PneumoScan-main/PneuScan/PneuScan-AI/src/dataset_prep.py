"""
PneuScan AI - RSNA Pneumonia Dataset Preparation & YOLO Conversion
-------------------------------------------------------------------
Converts the RSNA Pneumonia Detection Challenge dataset (DICOM images
and stage_2_train_labels.csv) into normalized YOLO detection format:
- images/train, images/val, images/test
- labels/train, labels/val, labels/test
- data.yaml (YOLO configuration)
"""

from pathlib import Path
import argparse
import random
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from .dicom_utils import read_dicom_image


def create_yolo_labels_for_patient(patient_rows, label_file_path, img_w=1024.0, img_h=1024.0):
    """
    Format bounding boxes into YOLO format:
    class_id x_center y_center width height (all normalized 0..1)
    """
    lines = []
    positive_rows = patient_rows[patient_rows["Target"] == 1]

    for _, row in positive_rows.iterrows():
        x = float(row["x"])
        y = float(row["y"])
        w = float(row["width"])
        h = float(row["height"])

        x_center = (x + w / 2.0) / img_w
        y_center = (y + h / 2.0) / img_h
        norm_w = w / img_w
        norm_h = h / img_h

        lines.append(f"0 {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

    # Empty file represents a negative/normal chest radiograph
    with open(label_file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def prepare_dataset(
    dicom_dir,
    csv_path,
    output_dir,
    train_ratio=0.80,
    val_ratio=0.10,
    test_ratio=0.10,
    max_samples=None,
    random_seed=42
):
    """
    Converts DICOM chest X-rays to JPG images and creates corresponding YOLO label txt files.
    """
    dicom_dir = Path(dicom_dir)
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    print(f"Loading annotations from: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Total annotation rows: {len(df)}")
    print(f"Unique patient scans: {df['patientId'].nunique()}")

    # Stratified split based on patient pneumonia positive/negative status
    patient_target = df.groupby("patientId")["Target"].max().reset_index()
    all_patients = patient_target["patientId"].values

    if max_samples and max_samples < len(all_patients):
        patient_target = patient_target.sample(n=max_samples, random_state=random_seed)
        all_patients = patient_target["patientId"].values
        print(f"Subsampled to {len(all_patients)} scans for quick preparation.")

    train_ids, test_val_ids = train_test_split(
        patient_target["patientId"],
        test_size=(1.0 - train_ratio),
        random_state=random_seed,
        stratify=patient_target["Target"]
    )

    val_prop = val_ratio / (val_ratio + test_ratio)
    test_val_target = patient_target[patient_target["patientId"].isin(test_val_ids)]
    val_ids, test_ids = train_test_split(
        test_val_target["patientId"],
        test_size=(1.0 - val_prop),
        random_state=random_seed,
        stratify=test_val_target["Target"]
    )

    splits = {
        "train": set(train_ids),
        "val": set(val_ids),
        "test": set(test_ids)
    }

    print(f"Split sizes - Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

    # Create destination directories
    for split in ["train", "val", "test"]:
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    processed = 0
    missing = 0

    for split_name, id_set in splits.items():
        print(f"\nProcessing {split_name} split ({len(id_set)} scans)...")
        for patient_id in id_set:
            dcm_file = dicom_dir / f"{patient_id}.dcm"
            if not dcm_file.exists():
                missing += 1
                continue

            jpg_file = output_dir / "images" / split_name / f"{patient_id}.jpg"
            label_file = output_dir / "labels" / split_name / f"{patient_id}.txt"

            if not jpg_file.exists():
                img, err = read_dicom_image(dcm_file)
                if img is None:
                    continue
                Image.fromarray(img).save(jpg_file, format="JPEG", quality=95)

            if not label_file.exists():
                patient_rows = df[df["patientId"] == patient_id]
                create_yolo_labels_for_patient(patient_rows, label_file)

            processed += 1
            if processed % 500 == 0:
                print(f"Processed: {processed} images")

    # Generate data.yaml
    yaml_content = f"""# PneuScan AI - YOLO11n Dataset Configuration
path: {output_dir.as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: pneumonia
"""
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print("\n=======================================================")
    print("Dataset preparation complete!")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"YOLO Configuration: {yaml_path.resolve()}")
    print(f"Processed: {processed} | Missing DICOMs: {missing}")
    print("=======================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert RSNA DICOM dataset to YOLO format.")
    parser.add_argument("--dicom_dir", type=str, default="stage_2_train_images", help="Path to DICOM directory")
    parser.add_argument("--csv_file", type=str, default="stage_2_train_labels.csv", help="Path to RSNA labels CSV")
    parser.add_argument("--output_dir", type=str, default="dataset_yolo", help="Destination YOLO folder")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional sample cap")
    args = parser.parse_args()

    prepare_dataset(args.dicom_dir, args.csv_file, args.output_dir, max_samples=args.max_samples)
