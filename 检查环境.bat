@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
"python\python.exe" scan_ocr.py --check
pause
