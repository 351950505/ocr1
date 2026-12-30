@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0\.."

if not exist "python\python.exe" (
  echo 请先运行“安装.bat”安装识别包基础环境。
  exit /b 1
)

echo 正在安装 RapidOCR ONNX Runtime 可选组件……
"python\python.exe" -m pip install --no-warn-script-location --upgrade --target "rapidocr-runtime" -r "setup\rapidocr-requirements.txt"
if errorlevel 1 (
  echo RapidOCR 安装失败，请保留本窗口里的错误信息。
  exit /b 1
)

"python\python.exe" -S -c "import sys; sys.path.insert(0, 'rapidocr-runtime'); from rapidocr_onnxruntime import RapidOCR; print('RapidOCR 已安装')"
if errorlevel 1 (
  echo RapidOCR 依赖检查失败。
  exit /b 1
)

echo RapidOCR 已安装。重启“启动.bat”后，可在网页中启用 RapidOCR 扫描复核。
exit /b 0
