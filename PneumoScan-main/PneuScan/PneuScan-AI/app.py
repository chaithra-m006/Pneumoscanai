"""
PneuScan AI - Root Application Runner
------------------------------------
College Major Project: Pneumonia Detection from Chest X-Rays using YOLO11n.
Launches the PneuScan AI web portal server.
"""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
WEB_APP_DIR = BASE_DIR / "web_app"
if not WEB_APP_DIR.exists() and (BASE_DIR / "Pneumonia-YOLO11n-main" / "web_app").exists():
    WEB_APP_DIR = BASE_DIR / "Pneumonia-YOLO11n-main" / "web_app"

for p in [str(BASE_DIR), str(WEB_APP_DIR.parent), str(WEB_APP_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from web_app.app import app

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
