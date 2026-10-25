"""
PneuScan AI - Strict Chest X-Ray Validation Test Suite
------------------------------------------------------
Validates that only genuine frontal human chest X-rays (CXR) are accepted,
and that all non-chest radiographs, ordinary photos, other scan modalities,
and corrupted files are strictly rejected before YOLOv11 inference.

Tests the 9 mandatory scenarios:
1. Valid chest X-ray showing pneumonia.
2. Valid chest X-ray without pneumonia (normal).
3. Skull X-ray.
4. Dental X-ray.
5. Hand or leg X-ray.
6. Abdominal X-ray.
7. Ordinary photograph (cat / portrait).
8. CT, MRI, or ultrasound image (brain CT).
9. Corrupted image file.
"""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.validator import validate_chest_xray_strict, STRICT_REJECTION_MESSAGE
from src.inference import PneuScanDetector

def run_tests():
    print()
    print("======================================================================")
    print("  PNEUSCAN AI - STRICT CHEST X-RAY VALIDATION TEST SUITE (9 CASES)")
    print("======================================================================")
    print()

    detector = PneuScanDetector()
    print("Initialized YOLOv11 Detector & ConvNeXt Anatomy Classifier successfully.\n")

    test_cases = [
        ("Case 1: Valid CXR with Pneumonia", BASE_DIR / "test_cases" / "1_valid_cxr_pneumonia.jpg", True),
        ("Case 2: Valid CXR Normal", BASE_DIR / "test_cases" / "2_valid_cxr_normal.jpg", True),
        ("Case 3: Skull X-Ray", BASE_DIR / "test_cases" / "3_skull_xray.jpg", False),
        ("Case 4: Dental Panoramic X-Ray", BASE_DIR / "test_cases" / "4_dental_xray.jpg", False),
        ("Case 5: Hand X-Ray", BASE_DIR / "test_cases" / "5_hand_xray.jpg", False),
        ("Case 6: Abdominal X-Ray", BASE_DIR / "test_cases" / "6_abdominal_xray.jpg", False),
        ("Case 7: Ordinary Photograph (Cat)", BASE_DIR / "test_cases" / "7_ordinary_photo.jpg", False),
        ("Case 8: Brain CT Scan", BASE_DIR / "test_cases" / "8_ct_scan.jpg", False),
        ("Case 9: Corrupted Image File", BASE_DIR / "test_cases" / "9_corrupted_file.jpg", False),
    ]

    results_table = []
    all_passed = True

    for title, path, should_accept in test_cases:
        print(f"----------------------------------------------------------------------")
        print(f">> Evaluating {title} [{path.name}]")

        # 1. Test standalone validator
        is_valid, user_msg, details = validate_chest_xray_strict(path)
        stage = details.get("stage")
        top_cls = details.get("top_class", "N/A")
        top_conf = details.get("top_confidence", 0.0) * 100.0
        reason = details.get("reason", "N/A")

        print(f"   [Validator Stage: {stage}] Accepted: {is_valid}")
        print(f"   [Classification]: Top='{top_cls}' ({top_conf:.1f}%) | Detail: {reason}")

        # 2. Test full inference engine: verify invalid images never reach YOLO
        pred_res = detector.predict(path)
        detector_valid = pred_res.get("is_valid_xray", False)
        reached_yolo = (pred_res.get("risk_level") != "INVALID IMAGE")
        msg = pred_res.get("message", "")

        msg_matches = (msg == STRICT_REJECTION_MESSAGE) if not should_accept else True
        passed_test = (is_valid == should_accept) and (detector_valid == should_accept) and (reached_yolo == should_accept) and msg_matches

        if not passed_test:
            all_passed = False
            status_str = "FAIL"
        else:
            status_str = "PASS"

        print(f"   [Detector Pipeline]: Accepted={detector_valid} | YOLO Executed={reached_yolo}")
        if not should_accept:
            print(f"   [Standard Rejection Message Matched]: {msg_matches}")
        else:
            print(f"   [Pneumonia Detections]: {pred_res.get('detections_count')} | Risk: {pred_res.get('risk_level')}")

        print(f"   [TEST STATUS]: >>> {status_str} <<< (Expected Accept={should_accept}, Got Accept={detector_valid})")

        results_table.append({
            "title": title,
            "filename": path.name,
            "expected": "ACCEPT" if should_accept else "REJECT",
            "actual": "ACCEPT" if detector_valid else "REJECT",
            "top_class": top_cls,
            "confidence": f"{top_conf:.1f}%",
            "yolo_reached": "YES" if reached_yolo else "NO (BLOCKED)",
            "status": status_str
        })

    print()
    print("======================================================================")
    print("                      DETAILED TEST SUMMARY TABLE                     ")
    print("======================================================================")
    print(f"{'Test Case':<32} | {'Expected':<8} | {'Actual':<8} | {'YOLO Executed':<14} | {'Status'}")
    print("-" * 75)
    for r in results_table:
        print(f"{r['title']:<32} | {r['expected']:<8} | {r['actual']:<8} | {r['yolo_reached']:<14} | [{r['status']}]")
    print("=" * 75)
    print()
    if all_passed:
        print(">>> SUCCESS: ALL 9 TEST CASES PASSED WITH 100% ACCURACY! <<<")
        print("Non-chest radiographs, ordinary photos, other modalities, and corrupted files")
        print("are strictly blocked before YOLOv11 pneumonia inference.")
    else:
        print(">>> WARNING: Some test cases did not produce the expected result. Check logs above. <<<")
    print()

    return all_passed

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
