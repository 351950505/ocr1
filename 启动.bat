@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
title PDF 本机识别程序（关闭这个窗口就会停止）
if not exist "python\python.exe" (
  echo 还没安装，请先双击 安装.bat
  pause
  exit /b 1
)
echo 正在启动本机识别程序，并打开网页 ...
echo 之后在网页里把 PDF 丢进去就行。用完关闭这个窗口即可。
echo.
"python\python.exe" scan_ocr.py --serve --open
echo.
echo 本机识别程序已停止。
pause

