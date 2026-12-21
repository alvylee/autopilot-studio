@echo off
chcp 65001 >nul
echo ============================================
echo   AutoPilot Studio - Windows EXE 一键打包
echo ============================================

cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建虚拟环境并安装依赖...
    python -m venv .venv
    .venv\Scripts\pip.exe install -r requirements.txt
)

echo [2/3] 检查 PyInstaller...
.venv\Scripts\pip.exe install pyinstaller

echo [3/3] 正在打包 AutoPilotStudio.exe ...
.venv\Scripts\pyinstaller.exe ^
    --noconfirm ^
    --onedir ^
    --windowed ^
    --name "AutoPilotStudio" ^
    --add-data "workflows;workflows" ^
    --add-data "assets;assets" ^
    --collect-all rapidocr_onnxruntime ^
    main.py

echo.
echo 打包完成！输出目录: dist\AutoPilotStudio\AutoPilotStudio.exe
pause
