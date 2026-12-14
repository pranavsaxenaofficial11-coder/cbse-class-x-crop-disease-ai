@echo off
TITLE AgriVision AI - Online Model Server & Persistent Tunnel
echo =====================================================================
echo       AgriVision AI - 1-Click Online Model Server & Tunnel
echo =====================================================================
echo.

:: 1. Virtual Environment Check
if exist "venv\Scripts\activate.bat" (
    echo [1/3] Activating Virtual Environment (venv)...
    call venv\Scripts\activate.bat
) else if exist "..\venv\Scripts\activate.bat" (
    echo [1/3] Activating Virtual Environment (..\venv)...
    call ..\venv\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment not found!
    echo Please double-click 'setup_machine_b.bat' first to install dependencies.
    pause
    exit /b 1
)

:: 2. Start Local AI Backend Server
echo [2/3] Launching Local AI Diagnostic Backend on Port 8000...
start "AgriVision AI Backend Engine" cmd /k "python -m uvicorn app.server:app --host 0.0.0.0 --port 8000"

:: Brief delay to allow server to initialize
timeout /t 3 /nobreak >nul

:: 3. Public HTTPS Tunnel Setup
echo.
echo [3/3] Setting Up Public HTTPS Tunnel...
echo.
echo Select Tunnel Mode:
echo   [1] Fixed URL (Localtunnel) - NEVER changes when restarted [DEFAULT]
echo   [2] Cloudflare Quick Tunnel - New trycloudflare.com URL each time
echo   [3] Cloudflare Named Tunnel - Fixed custom domain via token
echo.
set /p CHOICE="Enter choice (1, 2, or 3) [Press Enter for 1]: "
if "%CHOICE%"=="" set CHOICE=1

if "%CHOICE%"=="1" goto :LOCALTUNNEL_MODE
if "%CHOICE%"=="2" goto :CLOUDFLARE_QUICK
if "%CHOICE%"=="3" goto :CLOUDFLARE_NAMED

:LOCALTUNNEL_MODE
where npx >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo =====================================================================
    echo [NOTICE] 'npx' is not installed on this machine!
    echo 'npx' comes with Node.js. To install it, run in Command Prompt:
    echo     winget install OpenJS.NodeJS.LTS
    echo.
    echo Falling back to bundled 'bin\cloudflared.exe' (No Node.js needed)...
    echo =====================================================================
    timeout /t 3 /nobreak >nul
    goto :CLOUDFLARE_QUICK
)
set SUBDOMAIN=agrivision-farm-ai
if exist "config\tunnel_subdomain.txt" (
    set /p SUBDOMAIN=<config\tunnel_subdomain.txt
)
echo.
echo =====================================================================
echo  PERMANENT FIXED PUBLIC URL (Does NOT change across restarts):
echo    Dashboard:  https://%SUBDOMAIN%.loca.lt/app
echo    Admin / AI: https://%SUBDOMAIN%.loca.lt/admin
echo    API Health: https://%SUBDOMAIN%.loca.lt/health
echo.
echo  Keep this terminal window open while serving requests!
echo  (To change subdomain, edit config\tunnel_subdomain.txt)
echo =====================================================================
echo.
call npx --yes localtunnel --port 8000 --subdomain %SUBDOMAIN%
goto :END

:CLOUDFLARE_QUICK
echo.
echo =====================================================================
echo  Starting Cloudflare Quick Tunnel...
echo  (Notice: trycloudflare.com assigns a dynamic URL on each run)
echo =====================================================================
echo.
if exist "bin\cloudflared.exe" (
    bin\cloudflared.exe tunnel --url http://localhost:8000
) else if exist "cloudflared.exe" (
    cloudflared.exe tunnel --url http://localhost:8000
) else (
    call npx --yes localtunnel --port 8000
)
goto :END

:CLOUDFLARE_NAMED
if exist "config\tunnel_token.txt" (
    set /p CF_TOKEN=<config\tunnel_token.txt
) else (
    set /p CF_TOKEN="Paste your Cloudflare Tunnel Token: "
)
echo.
echo Starting Cloudflare Named Tunnel with permanent token...
if exist "bin\cloudflared.exe" (
    bin\cloudflared.exe tunnel run --token %CF_TOKEN%
) else (
    cloudflared.exe tunnel run --token %CF_TOKEN%
)
goto :END

:END
pause