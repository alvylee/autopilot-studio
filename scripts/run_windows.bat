@echo off
chcp 65001 >nul
echo ============================================
echo   AutoPilot Studio - Windows 一键安装与启动
echo ============================================

cd /d "%~dp0\.."

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10~3.12（安装时勾选 Add Python to PATH）
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 首次运行，正在创建虚拟环境并安装依赖（约 1~3 分钟）...
    python -m venv .venv
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\pip.exe install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [提示] 清华源安装失败，尝试官方源重试...
        .venv\Scripts\pip.exe install -r requirements.txt
    )
)

echo [2/2] 正在启动 AutoPilot Studio 图形界面...
start "" ".venv\Scripts\pythonw.exe" main.py
