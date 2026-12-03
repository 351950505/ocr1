@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
echo ================= PDF 识别包 · 安装，只需运行一次 =================
echo.
if not exist "setup\python-3.12.10-embed-amd64.zip" (
  echo 缺少 setup 文件夹里的文件，请重新解压完整的压缩包。
  pause
  exit /b 1
)

rem ---- 1. Python ----
if exist "python\python.exe" (
  echo [1/4] Python 已存在，跳过
) else (
  echo [1/4] 解压 Python ...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -Force -Path 'setup\python-3.12.10-embed-amd64.zip' -DestinationPath 'python'"
  if errorlevel 1 goto :fail
)
rem 打开 site，pip 装的库才能被找到
powershell -NoProfile -ExecutionPolicy Bypass -Command "(Get-Content 'python\python312._pth') -replace '^#import site','import site' | Set-Content -Encoding ASCII 'python\python312._pth'"

rem ---- 2. pip 和需要的库 ----
"python\python.exe" -c "import onnxruntime, numpy, PIL, pypdfium2" >nul 2>nul
if not errorlevel 1 (
  echo [2/4] 需要的库已安装，跳过
) else (
  echo [2/4] 安装 pip 和 onnxruntime、numpy、pillow、pypdfium2，需要联网，约 100MB ...
  "python\python.exe" "setup\get-pip.py" --no-warn-script-location
  if errorlevel 1 goto :fail
  "python\python.exe" -m pip install --no-warn-script-location onnxruntime numpy pillow pypdfium2
  if errorlevel 1 (
    echo 默认下载源失败，改用清华镜像重试 ...
    "python\python.exe" -m pip install --no-warn-script-location -i https://pypi.tuna.tsinghua.edu.cn/simple onnxruntime numpy pillow pypdfium2
    if errorlevel 1 goto :fail
  )
)

rem ---- 3. Tesseract 原生程序，装到本文件夹里的 tesseract 目录 ----
if exist "tesseract\tesseract.exe" (
  echo [3/4] Tesseract 已存在，跳过
) else (
  echo [3/4] 安装 Tesseract 到本文件夹的 tesseract 目录。如果弹出管理员确认，请点「是」...
  start /wait "" "setup\tesseract-ocr-w64-setup-5.4.0.20240606.exe" /S /D=%~dp0tesseract
)
if not exist "tesseract\tesseract.exe" (
  echo.
  echo 注意：Tesseract 没有装成功，它没有出现在 tesseract 文件夹里。
  echo 识别包仍然可以用，只是只有 PP-OCRv5 一个引擎，没有交叉核对。
  echo 想补装：双击 setup\tesseract-ocr-w64-setup-5.4.0.20240606.exe，安装路径选本文件夹下的 tesseract 目录。
)

rem ---- 4. 检查 ----
echo.
echo [4/4] 检查环境 ...
"python\python.exe" scan_ocr.py --check
echo.
echo 安装结束。以后双击 启动.bat，在打开的网页里直接丢 PDF 就行。
pause
exit /b 0

:fail
echo.
echo 安装失败了，请把上面的提示截图发给我。
pause
exit /b 1
