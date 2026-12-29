@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0\.."

if not exist "python\python.exe" (
  echo 请先运行「安装.bat」安装识别包基础环境。
  exit /b 1
)

echo 正在安装 PP-StructureV3 可选组件，下载量较大，请保持联网……
"python\python.exe" -m pip install --no-warn-script-location --upgrade --target "ppstructure-runtime" --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/ -r "setup\ppstructure-requirements.txt"
if errorlevel 1 (
  echo 默认下载源失败，改用清华镜像重试……
  "python\python.exe" -m pip install --no-warn-script-location --upgrade --target "ppstructure-runtime" -i https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cpu/ -r "setup\ppstructure-requirements.txt"
)
if errorlevel 1 (
  echo PP-StructureV3 安装失败，请保留本窗口里的错误信息。
  exit /b 1
)

"python\python.exe" -S "pp_structure_worker.py" --check
if errorlevel 1 (
  echo PP-StructureV3 依赖检查失败。
  exit /b 1
)

echo PP-StructureV3 已安装。回到网页后可勾选「PP-StructureV3 表格复核」。
exit /b 0
