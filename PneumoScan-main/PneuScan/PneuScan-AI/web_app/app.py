"""
PneuScan AI - Chest Radiography Neural Diagnostic Web Portal
-----------------------------------------------------------
College Major Project: Pneumonia Detection from Chest X-Rays using YOLO11n.
Integrates Ultralytics YOLO11n, CLAHE preprocessing, anatomical localization,
thermal opacity heatmaps, DICOM support, patient registry, and clinical history.
"""

from pathlib import Path
import os
import sys
import uuid
import shutil
import traceback
import cv2
import numpy as np
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    jsonify,
    send_file,
    session
)

# ============================================================
# PATHS CONFIGURATION & SYS.PATH SETUP
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
WORKSPACE_ROOT = PROJECT_DIR.parent

for p in [str(PROJECT_DIR), str(WORKSPACE_ROOT), str(BASE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from src.inference import (
    PneuScanDetector,
    MEDICAL_DISCLAIMER,
    INVALID_CHEST_XRAY_MESSAGE,
)
from src.dicom_utils import read_dicom_image
from src.history_db import (
    add_history_record,
    get_all_records,
    get_record_by_uuid,
    delete_record_by_uuid
)

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"
HEATMAP_FOLDER = BASE_DIR / "static" / "heatmaps"
SAMPLES_FOLDER = BASE_DIR / "static" / "samples"
RUNS_FOLDER = PROJECT_DIR / "runs" / "train" / "pneumonia_yolo_final"

for folder in [UPLOAD_FOLDER, RESULT_FOLDER, HEATMAP_FOLDER, SAMPLES_FOLDER]:
    folder.mkdir(parents=True, exist_ok=True)

# Copy static demo samples if missing from demo_images
if not (SAMPLES_FOLDER / "sample_affected_1.jpg").exists():
    demo_aff = PROJECT_DIR / "demo_images" / "affected"
    demo_norm = PROJECT_DIR / "demo_images" / "normal"
    if demo_aff.exists() and list(demo_aff.glob("*.jpg")):
        aff_files = list(demo_aff.glob("*.jpg"))
        shutil.copy2(aff_files[0], SAMPLES_FOLDER / "sample_affected_1.jpg")
        if len(aff_files) > 1:
            shutil.copy2(aff_files[1], SAMPLES_FOLDER / "sample_affected_2.jpg")
    if demo_norm.exists() and list(demo_norm.glob("*.jpg")):
        norm_files = list(demo_norm.glob("*.jpg"))
        shutil.copy2(norm_files[0], SAMPLES_FOLDER / "sample_normal_1.jpg")
        if len(norm_files) > 1:
            shutil.copy2(norm_files[1], SAMPLES_FOLDER / "sample_normal_2.jpg")

# ============================================================
# FLASK APP SETUP
# ============================================================
app = Flask(
    __name__,
    static_folder=str(BASE_DIR / "static"),
    template_folder=str(BASE_DIR / "templates")
)
app.secret_key = "pneuscan_college_project_major_secret_key_2026"
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["RESULT_FOLDER"] = str(RESULT_FOLDER)
app.config["HEATMAP_FOLDER"] = str(HEATMAP_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB max upload

# ============================================================
# INITIALIZE DETECTION ENGINE
# ============================================================
print("==========================================================")
print("  Initializing PneuScan AI Neural Core Engine...")
print("==========================================================")
detector = PneuScanDetector()
print("  PneuScan AI Core initialized successfully!")
print("==========================================================")


# ============================================================
# TRAINING METRICS SPECIFICATION (GROUND-TRUTH EXTRACTED)
# ============================================================
MODEL_METRICS = {
    "architecture": "Ultralytics YOLO11n (Nano Object Detection)",
    "parameters": "2.59 Million",
    "dataset": "RSNA Pneumonia Detection Challenge",
    "total_train_images": 26684,
    "input_resolution": "640 x 640",
    "training_epochs": 18,
    "early_stopping_patience": 8,
    "precision": 0.3179,
    "peak_precision": 0.3543,
    "recall": 0.3372,
    "peak_recall": 0.3454,
    "map50": 0.2661,
    "peak_map50": 0.2672,
    "map50_95": 0.0830,
    "box_loss": 2.0889,
    "class_loss": 2.9039,
    "dfl_loss": 2.0024
}


# ============================================================
# COMMON PNEUMONIA SYMPTOMS (dropdown on the patient details page)
# ============================================================
SYMPTOM_OPTIONS = [
    "Persistent cough",
    "Cough with phlegm / mucus",
    "Cough with blood",
    "Fever",
    "Chills and sweating",
    "Shortness of breath",
    "Rapid / shallow breathing",
    "Chest pain while breathing or coughing",
    "Wheezing",
    "Fatigue / weakness",
    "Loss of appetite",
    "Nausea / vomiting",
    "Confusion (especially in older adults)",
    "Multiple symptoms (describe in notes)",
    "No symptoms reported",
    "Other (describe in notes)",
]


# ============================================================
# IMAGE READING HELPER (JPG/PNG/DICOM)
# ============================================================
def load_image_any_format(file_path):
    """
    Read Chest X-Ray in JPG, JPEG, PNG, or DICOM (.dcm) format.
    Returns:
        tuple: (numpy.ndarray uint8 BGR/gray image, error_msg or None)
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".dcm":
        img, err = read_dicom_image(file_path)
        if img is None:
            return None, err or "Unable to parse DICOM image."
        return img, None

    img = cv2.imread(str(file_path))
    if img is None:
        return None, "Unable to read image file. Please provide a valid JPG, PNG, or DICOM."
    return img, None


def validate_dicom_metadata(file_path):
    """Reject clearly non-radiographic or explicitly non-chest DICOM metadata.

    Metadata is only a supporting check: it can be missing or incorrect and does
    not prove anatomy. Image-level screening is also performed by the detector.
    """
    if Path(file_path).suffix.lower() != ".dcm":
        return True, None
    try:
        import pydicom
        ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=False)
        modality = str(getattr(ds, "Modality", "")).strip().upper()
        body_part = str(getattr(ds, "BodyPartExamined", "")).strip().upper()
        if modality and modality not in {"CR", "DX", "DR", "XR"}:
            return False, f"Unsupported DICOM modality ({modality}). Upload a chest radiograph."
        if body_part and not any(term in body_part for term in ("CHEST", "THORAX", "LUNG")):
            return False, f"DICOM metadata identifies the body part as '{body_part}', not chest. Upload a chest X-ray."
        return True, None
    except ImportError:
        return True, None
    except Exception:
        return False, "The DICOM file could not be validated. Please upload a valid chest X-ray DICOM."


def count_history_records():
    """Total number of saved patient records (never fails the page)."""
    try:
        return len(get_all_records(limit=100000))
    except Exception as exc:
        print(f"[Warning] Could not read history: {exc}")
        return 0


def get_patient_history(limit=1000):
    """Return recent diagnostic records for the patient-details page."""
    try:
        return get_all_records(limit=limit)
    except Exception as exc:
        print(f"[Warning] Could not load patient history: {exc}")
        traceback.print_exc()
        return []


def render_error_view(error_msg, original_url=None, conf_thresh=0.04, use_clahe=True, use_tta=True, patient_info=None):
    user = session.get("user", "Dr. Clinician")
    return render_template(
        "index.html",
        result=error_msg,
        original_image=original_url,
        enhanced_image=None,
        result_image=None,
        heatmap_image=None,
        detections=0,
        boxes=[],
        risk_level="INVALID IMAGE",
        localization="Non-Radiograph Uploaded",
        max_confidence=0,
        avg_confidence=0,
        total_area_pct=0,
        model_choice="ensemble",
        conf_thresh=conf_thresh,
        clahe_enabled=use_clahe,
        tta_enabled=use_tta,
        is_valid_xray=False,
        disclaimer=MEDICAL_DISCLAIMER,
        metrics=MODEL_METRICS,
        user=user,
        patient_info=patient_info or {},
        history_count=count_history_records(),
        history_saved=True
    )


# ============================================================
# AUTHENTICATION DISABLED FOR LOCAL ACADEMIC DEMONSTRATION
# ============================================================
@app.route("/login", methods=["GET", "POST"])
def login():
    return redirect(url_for("home"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ============================================================
# DIAGNOSTIC WORKSPACE ROUTES
# ============================================================
    
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        patient_name = request.form.get("patient_name", "").strip()
        patient_id = request.form.get("patient_id", "").strip()
        patient_age = request.form.get("patient_age", "").strip()
        patient_gender = request.form.get("patient_gender", "").strip()
        symptoms = request.form.get("symptoms", "").strip()
        clinical_notes = request.form.get("clinical_notes", "").strip()

        form_data = {
            "patient_name": patient_name,
            "patient_id": patient_id,
            "patient_age": patient_age,
            "patient_gender": patient_gender,
            "symptoms": symptoms,
            "clinical_notes": clinical_notes,
        }

        if not all([patient_name, patient_id, patient_age, patient_gender]):
            return render_template(
                "patient_details.html",
                form_data=form_data,
                symptom_options=SYMPTOM_OPTIONS,
                error="Please complete all required patient details.",
                records=get_patient_history()
            )

        if symptoms and symptoms not in SYMPTOM_OPTIONS:
            symptoms = ""
            form_data["symptoms"] = ""

        try:
            age = int(patient_age)
            if age < 0 or age > 120:
                raise ValueError
        except ValueError:
            return render_template(
                "patient_details.html",
                form_data=form_data,
                symptom_options=SYMPTOM_OPTIONS,
                error="Please enter a valid age between 0 and 120.",
                records=get_patient_history()
            )

        session["patient_info"] = {
            "name": patient_name,
            "id": patient_id,
            "age": patient_age,
            "gender": patient_gender,
            "symptoms": symptoms,
            "notes": clinical_notes,
        }

        return redirect(url_for("diagnostic_center"))

    # Opening the site always starts on the patient details page.
    return render_template(
        "patient_details.html",
        form_data={},
        symptom_options=SYMPTOM_OPTIONS,
        error=None,
        records=get_patient_history()
    )


@app.route("/new-patient")
def new_patient():
    """Clear the current patient and go back to the patient details page."""
    session.pop("patient_info", None)
    return redirect(url_for("home"))


@app.route("/diagnostic-center")
def diagnostic_center():
    patient_info = session.get("patient_info")

    if not patient_info:
        return redirect(url_for("home"))

    user = session.get("user", "Dr. Radiologist")

    return render_template(
        "index.html",
        result=None,
        original_image=None,
        enhanced_image=None,
        result_image=None,
        heatmap_image=None,
        detections=0,
        boxes=[],
        risk_level="CLEAR",
        localization="None",
        max_confidence=0,
        avg_confidence=0,
        total_area_pct=0,
        model_choice="ensemble",
        conf_thresh=0.04,
        clahe_enabled=True,
        tta_enabled=True,
        is_valid_xray=True,
        disclaimer=MEDICAL_DISCLAIMER,
        metrics=MODEL_METRICS,
        user=user,
        patient_info=patient_info,
        history_count=count_history_records(),
        history_saved=True
    )


@app.route("/history")
def history():
    user = session.get("user", "Dr. Radiologist")
    try:
        records = get_all_records(limit=1000)
    except Exception:
        traceback.print_exc()
        records = []
    return render_template("history.html", records=records, user=user)


@app.route("/api/history/<record_uuid>/delete", methods=["POST"])
def delete_history_item(record_uuid):
    try:
        delete_record_by_uuid(record_uuid)
        return jsonify({"success": True})
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(exc)}), 500


@app.route("/api/samples")
def get_samples():
    sample_list = [
        {
            "id": "affected_1",
            "name": "Bilateral Infiltrate (Pneumonia)",
            "type": "affected",
            "filename": "sample_affected_1.jpg"
        },
        {
            "id": "affected_2",
            "name": "Faint Opacity (Early Stage)",
            "type": "affected",
            "filename": "sample_affected_2.jpg"
        },
        {
            "id": "normal_1",
            "name": "Healthy Clear Chest X-Ray 1",
            "type": "normal",
            "filename": "sample_normal_1.jpg"
        },
        {
            "id": "normal_2",
            "name": "Healthy Clear Chest X-Ray 2",
            "type": "normal",
            "filename": "sample_normal_2.jpg"
        },
    ]
    return jsonify({"success": True, "samples": sample_list})


@app.route("/api/metrics")
def get_metrics():
    return jsonify({"success": True, "metrics": MODEL_METRICS})


@app.route("/results-plot")
def serve_results_plot():
    plot_file = RUNS_FOLDER / "results.png"
    if plot_file.exists():
        return send_file(str(plot_file), mimetype="image/png")
    return "Plot not generated yet", 404


@app.route("/analyze", methods=["POST"])
def analyze():
    user = session.get("user", "Dr. Radiologist")

    # Patient information must come from the first-page form.
    # Do not accept replacement patient identity fields from the X-ray form.
    patient_info = session.get("patient_info")
    if not patient_info:
        return redirect(url_for("home"))

    patient_name = patient_info["name"]
    patient_id = patient_info["id"]
    patient_age = patient_info["age"]
    patient_gender = patient_info["gender"]
    symptoms = patient_info.get("symptoms", "")
    clinical_notes = patient_info.get("notes", "").strip()

    if symptoms:
        clinical_notes = f"Symptoms: {symptoms}. {clinical_notes}".strip()

    patient_info = {
        "name": patient_name,
        "id": patient_id,
        "age": patient_age,
        "gender": patient_gender,
        "symptoms": symptoms,
        "notes": clinical_notes,
    }

    model_choice = request.form.get("model_choice", "ensemble")

    try:
        conf_thresh = float(request.form.get("conf_thresh", 0.04))
    except (ValueError, TypeError):
        conf_thresh = 0.04

    try:
        iou_thresh = float(request.form.get("iou_thresh", 0.45))
    except (ValueError, TypeError):
        iou_thresh = 0.45

    conf_thresh = max(0.01, min(0.95, conf_thresh))
    iou_thresh = max(0.10, min(0.95, iou_thresh))

    use_clahe = request.form.get("use_clahe") in ["true", "on", "1", True]
    use_tta = request.form.get("use_tta") in ["true", "on", "1", True]
    ensemble_mode = (model_choice == "ensemble")

    sample_name = request.form.get("sample_name", "").strip()
    file = request.files.get("xray")

    unique_name = ""
    upload_path = None

    if sample_name:
        sample_filename = Path(sample_name).name
        sample_path = SAMPLES_FOLDER / sample_filename
        if not sample_path.exists():
            return render_error_view("Selected preset sample was not found.", conf_thresh=conf_thresh, patient_info=patient_info)

        unique_name = f"sample_{uuid.uuid4().hex[:8]}.jpg"
        upload_path = UPLOAD_FOLDER / unique_name
        shutil.copy2(sample_path, upload_path)

    elif file and file.filename != "":
        allowed_exts = {".jpg", ".jpeg", ".png", ".dcm"}
        ext = Path(file.filename).suffix.lower()
        if ext not in allowed_exts:
            return render_error_view(
                "Unsupported file format. Please upload JPG, PNG, or DICOM (.dcm).",
                conf_thresh=conf_thresh,
                patient_info=patient_info
            )

        unique_name = f"{uuid.uuid4().hex}{ext}"
        upload_path = UPLOAD_FOLDER / unique_name
        file.save(str(upload_path))

    else:
        return render_error_view(
            "No image selected. Please upload a frontal chest X-ray (JPG, PNG or DICOM).",
            conf_thresh=conf_thresh,
            use_clahe=use_clahe,
            use_tta=use_tta,
            patient_info=patient_info,
        )

    # Read image
    img, read_err = load_image_any_format(upload_path)
    if img is None:
        upload_path.unlink(missing_ok=True)
        return render_error_view(
            read_err or "Unable to read image file.",
            conf_thresh=conf_thresh,
            use_clahe=use_clahe,
            use_tta=use_tta,
            patient_info=patient_info,
        )

    # Never run YOLO unless a validated chest-view classifier accepts the image.
    is_valid_xray, user_msg, validation_details = detector.validate_chest_xray(img)
    if not is_valid_xray:
        upload_path.unlink(missing_ok=True)
        return render_error_view(
            INVALID_CHEST_XRAY_MESSAGE,
            conf_thresh=conf_thresh,
            use_clahe=use_clahe,
            use_tta=use_tta,
            patient_info=patient_info,
        )

    metadata_ok, _ = validate_dicom_metadata(upload_path)
    if not metadata_ok:
        upload_path.unlink(missing_ok=True)
        return render_error_view(
            INVALID_CHEST_XRAY_MESSAGE,
            conf_thresh=conf_thresh,
            use_clahe=use_clahe,
            use_tta=use_tta,
            patient_info=patient_info,
        )

    # For DICOM files, save a browser-viewable JPG
    if Path(unique_name).suffix.lower() == ".dcm":
        display_name = f"{Path(unique_name).stem}.jpg"
        display_path = UPLOAD_FOLDER / display_name
        cv2.imwrite(str(display_path), img)
    else:
        display_name = unique_name

    # Run inference engine
    results = detector.predict(
        image_input=img,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        use_clahe=use_clahe,
        use_tta=use_tta,
        ensemble_mode=ensemble_mode
    )

    if not results["is_valid_xray"]:
        return render_error_view(
            results["message"],
            url_for("static", filename=f"uploads/{display_name}"),
            conf_thresh=conf_thresh,
            use_clahe=use_clahe,
            use_tta=use_tta,
            patient_info=patient_info
        )

    # Save enhanced image for UI comparison
    enhanced_name = f"enhanced_{display_name}"
    cv2.imwrite(str(UPLOAD_FOLDER / enhanced_name), results["enhanced_image"])

    # Save annotated detection image
    result_filename = f"result_{display_name}"
    cv2.imwrite(str(RESULT_FOLDER / result_filename), results["annotated_image"])

    # Save thermal heatmap image
    heatmap_filename = f"heatmap_{display_name}"
    cv2.imwrite(str(HEATMAP_FOLDER / heatmap_filename), results["heatmap_image"])

    orig_url = url_for("static", filename=f"uploads/{display_name}")
    enhanced_url = url_for("static", filename=f"uploads/{enhanced_name}")
    res_url = url_for("static", filename=f"results/{result_filename}")
    heat_url = url_for("static", filename=f"heatmaps/{heatmap_filename}")

    # Record into SQLite Diagnostic History Database
    history_saved = True
    try:
        add_history_record(
            patient_name=patient_name,
            patient_id=patient_id,
            patient_age=patient_age,
            patient_gender=patient_gender,
            clinical_notes=clinical_notes,
            result_summary=results["message"],
            detections_count=results["detections_count"],
            peak_confidence=results["max_confidence"],
            localization=results["localization"],
            risk_category=results["risk_level"],
            total_area_pct=results["total_area_pct"],
            original_image=orig_url,
            result_image=res_url,
            heatmap_image=heat_url,
            boxes=results["boxes"]
        )
    except Exception:
        history_saved = False
        print("[ERROR] Failed to record patient history:")
        traceback.print_exc()

    return render_template(
        "index.html",
        result=results["message"],
        original_image=orig_url,
        enhanced_image=enhanced_url,
        result_image=res_url,
        heatmap_image=heat_url,
        detections=results["detections_count"],
        boxes=results["boxes"],
        risk_level=results["risk_level"],
        localization=results["localization"],
        max_confidence=results["max_confidence"],
        avg_confidence=results["avg_confidence"],
        total_area_pct=results["total_area_pct"],
        model_choice=model_choice,
        conf_thresh=conf_thresh,
        clahe_enabled=use_clahe,
        tta_enabled=use_tta,
        is_valid_xray=True,
        disclaimer=results["disclaimer"],
        metrics=MODEL_METRICS,
        user=user,
        patient_info=patient_info,
        history_count=count_history_records(),
        history_saved=history_saved
    )


# ============================================================
# PROGRAMMATIC INFERENCE API WITH STRICT CXR VALIDATION
# ============================================================
@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Programmatic REST API for pneumonia detection with strict CXR validation.
    Enforces that invalid images are rejected before YOLOv11 inference.
    """
    file = request.files.get("xray") or request.files.get("image")
    if not file or file.filename == "":
        return jsonify({
            "success": False,
            "is_valid_xray": False,
            "error": "No image file provided."
        }), 400

    ext = Path(file.filename).suffix.lower()
    allowed_exts = {".jpg", ".jpeg", ".png", ".dcm"}
    if ext not in allowed_exts:
        return jsonify({
            "success": False,
            "is_valid_xray": False,
            "error": INVALID_CHEST_XRAY_MESSAGE
        }), 400

    temp_name = f"api_{uuid.uuid4().hex}{ext}"
    temp_path = UPLOAD_FOLDER / temp_name
    file.save(str(temp_path))

    try:
        img, read_err = load_image_any_format(temp_path)
        if img is None:
            temp_path.unlink(missing_ok=True)
            return jsonify({
                "success": False,
                "is_valid_xray": False,
                "error": INVALID_CHEST_XRAY_MESSAGE
            }), 400

        # Strict validation check
        is_valid, validation_msg, validation_details = detector.validate_chest_xray(img)
        if not is_valid:
            temp_path.unlink(missing_ok=True)
            return jsonify({
                "success": False,
                "is_valid_xray": False,
                "error": INVALID_CHEST_XRAY_MESSAGE,
                "validation_details": validation_details
            }), 400

        # DICOM metadata check
        metadata_ok, _ = validate_dicom_metadata(temp_path)
        if not metadata_ok:
            temp_path.unlink(missing_ok=True)
            return jsonify({
                "success": False,
                "is_valid_xray": False,
                "error": INVALID_CHEST_XRAY_MESSAGE
            }), 400

        # Run YOLO detection only on validated Chest X-Ray
        conf_thresh = float(request.form.get("conf_thresh", 0.04))
        results = detector.predict(img, conf_thresh=conf_thresh)
        temp_path.unlink(missing_ok=True)

        return jsonify({
            "success": True,
            "is_valid_xray": True,
            "message": results["message"],
            "detections_count": results["detections_count"],
            "max_confidence": results["max_confidence"],
            "risk_level": results["risk_level"],
            "localization": results["localization"],
            "boxes": results["boxes"]
        })
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        return jsonify({
            "success": False,
            "error": f"Server processing error: {str(exc)}"
        }), 500


# ============================================================
# MAIN ENTRYPOINT
# ============================================================
if __name__ == "__main__":
    print()
    print("==========================================================")
    print("  PNEUSCAN AI - CHEST RADIOGRAPHY DETECTION SERVER")
    print("==========================================================")
    print("  Status: Server Active & Ready")
    print("  Web Portal: http://127.0.0.1:5000")
    print("==========================================================")
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
