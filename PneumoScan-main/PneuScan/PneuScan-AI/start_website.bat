@echo off
title PneuScan AI - Chest Radiography Web Server
cd /d "%~dp0web_app"

echo ==========================================================
echo Starting PneuScan AI Server...
echo ==========================================================
echo Opening web interface in browser...

start "" http://127.0.0.1:5000

python app.py

pause