@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist "python\python.exe" (
  echo 还没安装，请先双击 安装.bat
  pause
  exit /b 1
)
if "%~1"=="" (
  echo 用法：把一个或多个扫描 PDF 拖到本文件 运行.bat 上。
  pause
  exit /b 0
)
"python\python.exe" scan_ocr.py %*
echo.
echo 识别完成。把 PDF 和同名的 .ocr.json 一起拖进「PDF 转 Excel」网页，就不用再在浏览器里识别了。
pause
