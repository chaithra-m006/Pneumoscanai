import os
import pandas as pd
import pydicom

IMAGE_DIR = "stage_2_train_images"
CSV_FILE = "stage_2_train_labels.csv"

print("Checking dataset...")

df = pd.read_csv(CSV_FILE)

print("\nCSV loaded successfully!")
print("Number of annotation rows:", len(df))

print("\nCSV columns:")
print(df.columns.tolist())

files = os.listdir(IMAGE_DIR)
dcm_files = [f for f in files if f.lower().endswith(".dcm")]

print("\nDICOM images found:", len(dcm_files))

if dcm_files:
    first_file = os.path.join(IMAGE_DIR, dcm_files[0])
    ds = pydicom.dcmread(first_file)

    print("\nFirst DICOM image opened successfully!")
    print("File:", dcm_files[0])
    print("Image size:", ds.Rows, "x", ds.Columns)

print("\nDATASET CHECK COMPLETED!")