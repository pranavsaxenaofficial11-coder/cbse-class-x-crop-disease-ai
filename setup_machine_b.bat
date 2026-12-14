@echo off
TITLE AgriVision AI - Machine B Setup
echo =====================================================================
echo           AgriVision AI - Secondary Machine Setup Script
echo =====================================================================
echo.

:: Detect Python launcher or python executable
set PY_CMD=
py -3.11 --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set PY_CMD=py -3.11
    goto :FOUND_PY
)

py -3.10 --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set PY_CMD=py -3.10
    goto :FOUND_PY
)

python --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set PY_CMD=python
    goto :FOUND_PY
)

echo [ERROR] Python was not found in PATH!
echo.
echo Please install Python 3.11 (NOT 3.13) from:
echo https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
echo.
echo IMPORTANT: Check the box 'Add python.exe to PATH' during installation!
pause
exit /b 1

:FOUND_PY
echo Checking Python version with %PY_CMD%...
%PY_CMD% -c "import sys; print(f'Detected Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'); sys.exit(1 if sys.version_info.minor >= 13 else 0)"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo =====================================================================
    echo [ERROR] You are running Python 3.13!
    echo PyTorch, CUDA, and OpenVINO do NOT support Python 3.13 on Windows yet.
    echo.
    echo Please uninstall Python 3.13 and install Python 3.11 instead:
    echo Direct link: https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
    echo (Make sure to check 'Add python.exe to PATH')
    echo =====================================================================
    pause
    exit /b 1
)

echo.
echo [1/3] Creating fresh Python Virtual Environment (venv)...
if exist "venv" (
    echo Existing venv found, removing old environment...
    rmdir /s /q venv
)
%PY_CMD% -m venv venv
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Failed to create venv.
    pause
    exit /b 1
)

echo.
echo [2/3] Activating Virtual Environment...
call venv\Scripts\activate.bat

echo.
echo [3/3] Installing Dependencies (PyTorch, Transformers, OpenVINO, FastAPI)...
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_gpu.txt
pip install psutil imagehash opencv-python requests fastapi uvicorn pydantic

where npx >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [NOTE] 'npx' (Node.js) is not installed on this machine.
    echo To enable permanent fixed URLs with Localtunnel, run: winget install OpenJS.NodeJS.LTS
    echo (Otherwise, the bundled bin\cloudflared.exe will be used automatically).
)

echo.
echo =====================================================================
echo  Setup Complete! 
echo  To start the online model server, double-click: run_online_server.bat
echo =====================================================================
pause
