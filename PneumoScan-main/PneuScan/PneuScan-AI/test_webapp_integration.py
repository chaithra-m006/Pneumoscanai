"""
PneuScan AI - Flask Web App & REST API Validation Integration Test
------------------------------------------------------------------
Verifies:
1. Valid CXR renders detection results, bounding boxes, and metrics without error.
2. Non-chest radiographs (Skull, Hand, etc.) and photos are rejected with:
   "Invalid Image! Please upload a valid human chest X-ray image for pneumonia detection. Images of other body parts, photographs, and other medical scans are not supported."
3. Quantitative metrics, bounding box tabs, and CDSS advice are completely hidden on rejected images.
4. Programmatic REST API (/api/predict) enforces strict CXR validation with HTTP 400 on invalid images.
"""

from pathlib import Path
import io
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from web_app.app import app
from src.validator import STRICT_REJECTION_MESSAGE

def run_integration_tests():
    print()
    print("======================================================================")
    print("      PNEUSCAN AI - FLASK WEB APP & API INTEGRATION TEST SUITE       ")
    print("======================================================================")

    client = app.test_client()

    with client.session_transaction() as sess:
        sess['patient_info'] = {
            'name': 'Test Patient',
            'id': 'PT-1001',
            'age': '45',
            'gender': 'Male',
            'symptoms': 'Persistent cough',
            'notes': 'Automated validation test'
        }

    # 1. Valid CXR with Pneumonia
    print("\n>> 1. Testing Web Portal /analyze with Valid CXR (Pneumonia)...")
    with open('test_cases/1_valid_cxr_pneumonia.jpg', 'rb') as f:
        resp = client.post('/analyze', data={'xray': (io.BytesIO(f.read()), 'valid_cxr.jpg')}, content_type='multipart/form-data')
    assert resp.status_code == 200, f"Expected HTTP 200, got {resp.status_code}"
    html = resp.data.decode('utf-8')
    has_invalid_banner = ('class="result-banner result-invalid"' in html)
    has_viewer = ('viewer-img active' in html)
    print(f"   Rejection Banner Present: {has_invalid_banner} (Expected: False)")
    print(f"   Diagnostic Viewer Present: {has_viewer} (Expected: True)")
    assert not has_invalid_banner, "Rejection banner should not appear on valid CXR"
    assert has_viewer, "Viewer should appear on valid CXR"
    print("   [STATUS]: PASS")

    # 2. Skull X-Ray
    print("\n>> 2. Testing Web Portal /analyze with Non-Chest Image (Skull X-Ray)...")
    with open('test_cases/3_skull_xray.jpg', 'rb') as f:
        resp = client.post('/analyze', data={'xray': (io.BytesIO(f.read()), 'skull.jpg')}, content_type='multipart/form-data')
    assert resp.status_code == 200, f"Expected HTTP 200, got {resp.status_code}"
    html = resp.data.decode('utf-8')
    has_invalid_banner = ('class="result-banner result-invalid"' in html)
    has_exact_msg = (STRICT_REJECTION_MESSAGE in html)
    has_suspect_metric = ('Suspect Regions' in html)
    has_cdss = ('<div class="cdss-card' in html)

    print(f"   Rejection Banner Present: {has_invalid_banner} (Expected: True)")
    print(f"   Standard Message Match: {has_exact_msg} (Expected: True)")
    print(f"   Metrics Suppressed: {not has_suspect_metric} (Expected: True)")
    print(f"   CDSS Advice Suppressed: {not has_cdss} (Expected: True)")
    assert has_invalid_banner, "Rejection banner must appear for skull X-ray"
    assert has_exact_msg, "Exact rejection message must match"
    assert not has_suspect_metric, "Metrics must be hidden for invalid image"
    assert not has_cdss, "CDSS must be hidden for invalid image"
    print("   [STATUS]: PASS")

    # 3. Ordinary Photograph
    print("\n>> 3. Testing Web Portal /analyze with Ordinary Photograph (Cat)...")
    with open('test_cases/7_ordinary_photo.jpg', 'rb') as f:
        resp = client.post('/analyze', data={'xray': (io.BytesIO(f.read()), 'cat.jpg')}, content_type='multipart/form-data')
    assert resp.status_code == 200, f"Expected HTTP 200, got {resp.status_code}"
    html = resp.data.decode('utf-8')
    assert 'class="result-banner result-invalid"' in html
    assert STRICT_REJECTION_MESSAGE in html
    assert 'Suspect Regions' not in html
    print("   Rejection Banner Present: True | Exact Message: True | Metrics Suppressed: True")
    print("   [STATUS]: PASS")

    # 4. REST API Endpoint: Non-Chest Image (Hand X-Ray)
    print("\n>> 4. Testing REST API /api/predict with Non-Chest Image (Hand X-Ray)...")
    with open('test_cases/5_hand_xray.jpg', 'rb') as f:
        resp = client.post('/api/predict', data={'xray': (io.BytesIO(f.read()), 'hand.jpg')}, content_type='multipart/form-data')
    json_data = resp.get_json()
    print(f"   HTTP Status: {resp.status_code} (Expected: 400)")
    print(f"   is_valid_xray: {json_data.get('is_valid_xray')} (Expected: False)")
    print(f"   Error: {json_data.get('error')}")
    assert resp.status_code == 400
    assert json_data.get('is_valid_xray') is False
    assert json_data.get('error') == STRICT_REJECTION_MESSAGE
    print("   [STATUS]: PASS")

    # 5. REST API Endpoint: Valid Chest X-Ray
    print("\n>> 5. Testing REST API /api/predict with Valid Chest X-Ray...")
    with open('test_cases/1_valid_cxr_pneumonia.jpg', 'rb') as f:
        resp = client.post('/api/predict', data={'xray': (io.BytesIO(f.read()), 'valid_cxr.jpg')}, content_type='multipart/form-data')
    json_data = resp.get_json()
    print(f"   HTTP Status: {resp.status_code} (Expected: 200)")
    print(f"   is_valid_xray: {json_data.get('is_valid_xray')} (Expected: True)")
    print(f"   Pneumonia Opacities Detected: {json_data.get('detections_count')}")
    assert resp.status_code == 200
    assert json_data.get('is_valid_xray') is True
    assert json_data.get('success') is True
    print("   [STATUS]: PASS")

    print("\n======================================================================")
    print("  >>> SUCCESS: ALL WEB APP & REST API INTEGRATION TESTS PASSED! <<<   ")
    print("======================================================================\n")
    return True

if __name__ == "__main__":
    success = run_integration_tests()
    sys.exit(0 if success else 1)
