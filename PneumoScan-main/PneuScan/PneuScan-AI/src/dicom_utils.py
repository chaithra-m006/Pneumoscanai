"""
PneuScan AI - DICOM Processing & Radiography Utilities
------------------------------------------------------
Provides robust medical imaging utilities for reading, normalizing,
windowing, and converting Chest Radiograph DICOM files (.dcm)
for neural network inference and browser visualization.
"""

from pathlib import Path
import cv2
import numpy as np
import pydicom


def read_dicom_image(dcm_path):
    """
    Read a DICOM (.dcm) chest X-ray file and convert to uint8 2D grayscale array.

    Handles:
    - Missing PixelData attribute
    - RescaleSlope and RescaleIntercept
    - MONOCHROME1 vs MONOCHROME2 photometric interpretation (inversion)
    - Min-max dynamic range scaling to 0..255 uint8
    - Multi-frame DICOMs (selects first frame)

    Returns:
        tuple: (numpy.ndarray uint8 image, error_message str or None)
    """
    path = Path(dcm_path)
    if not path.exists():
        return None, f"DICOM file not found: {path}"

    try:
        ds = pydicom.dcmread(str(path))

        if not hasattr(ds, "PixelData"):
            return None, "The DICOM file does not contain pixel data."

        pixel_array = ds.pixel_array
        if pixel_array is None or pixel_array.size == 0:
            return None, "The DICOM file contains empty pixel data."

        # Convert to float for accurate rescaling
        img = pixel_array.astype(np.float32)

        # Apply DICOM rescale slope and intercept if present
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        img = img * slope + intercept

        # Safe min-max normalization to 0..255
        img_min = float(np.min(img))
        img_max = float(np.max(img))

        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min) * 255.0
        else:
            img = np.zeros_like(img)

        img = np.clip(img, 0, 255).astype(np.uint8)

        # Handle MONOCHROME1 (minimum pixel value intended to be displayed as white)
        photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper().strip()
        if photometric == "MONOCHROME1":
            img = 255 - img

        # Some DICOMs contain multiple frames; take the first frame
        if img.ndim == 3:
            img = img[0]

        if img.ndim != 2:
            return None, f"Unsupported DICOM pixel shape: {img.shape}"

        return img, None

    except Exception as exc:
        return None, f"Error reading DICOM file ({path.name}): {str(exc)}"


def convert_dicom_to_jpg(dcm_path, output_jpg_path, quality=95):
    """
    Convert a DICOM file to standard JPEG for browser display and disk storage.

    Returns:
        tuple: (bool success, error_message str or None)
    """
    img, err = read_dicom_image(dcm_path)
    if img is None:
        return False, err

    output_path = Path(output_jpg_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(
        str(output_path),
        img,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )

    if not success:
        return False, f"Failed to write JPEG to {output_jpg_path}"

    return True, None


def get_dicom_metadata(dcm_path):
    """
    Extract safe non-PHI metadata useful for radiological demonstration.
    """
    try:
        ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
        return {
            "modality": getattr(ds, "Modality", "CR / DX"),
            "body_part": getattr(ds, "BodyPartExamined", "CHEST"),
            "view_position": getattr(ds, "ViewPosition", "PA / AP"),
            "rows": getattr(ds, "Rows", None),
            "columns": getattr(ds, "Columns", None),
            "photometric": getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
        }
    except Exception:
        return {}
