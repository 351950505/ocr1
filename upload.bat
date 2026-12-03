@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

:: 已去掉原地址中 .git 前多余的斜杠
set "REPO_URL=https://github.com/351950505/OCR.git"

where git >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Git，请先安装 Git for Windows。
    pause
    exit /b 1
)

if not exist ".gitignore" (
    (
        echo __pycache__/
        echo *.pyc
        echo venv/
        echo .venv/
        echo .idea/
        echo .vscode/
        echo .DS_Store
    ) > .gitignore
)

if not exist ".git" (
    git init
)

git remote get-url origin >nul 2>&1
if errorlevel 1 (
    git remote add origin "%REPO_URL%"
) else (
    git remote set-url origin "%REPO_URL%"
)

git branch -M main
git add .

git diff --cached --quiet
if errorlevel 1 (
    set /p "MSG=请输入提交说明（直接回车默认为 update）: "
    if "!MSG!"=="" set "MSG=update"
    git commit -m "!MSG!"
) else (
    echo 没有新的文件改动需要提交，直接尝试推送...
)

git push -u origin main
if errorlevel 1 (
    echo.
    echo [提示] 推送失败。如果 GitHub 仓库里已有 README 等文件，请先在 Git Bash 执行：
    echo git pull origin main --allow-unrelated-histories
    echo 然后再重新双击运行本脚本。
) else (
    echo.
    echo [成功] 已上传到 %REPO_URL%
)

pause