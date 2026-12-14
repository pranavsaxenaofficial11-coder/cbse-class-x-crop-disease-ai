@echo off
TITLE AgriVision AI - Machine B Edge Sync and Continuous Training Engine (20 GB RAM Profile)
echo =====================================================================
echo    AgriVision AI - Machine B Training Rig (20 GB RAM + Full Unfreeze)
echo =====================================================================
echo.

:: High-Capacity Memory & Parameter Unfreezing Configuration
set TARGET_RAM_GB=20
set UNFREEZE_ALL=1

:: Configure Server URL (Change to your Machine A IP or Render URL)
if "%AGRI_SERVER_URL%"=="" (
    set /p SERVER_INPUT="Enter Server URL (e.g. http://192.168.0.109:8000 or Render URL) [Default: http://192.168.0.109:8000]: "
    if "%SERVER_INPUT%"=="" (
        set AGRI_SERVER_URL=http://192.168.0.109:8000
    ) else (
        set AGRI_SERVER_URL=%SERVER_INPUT%
    )
)

echo Target Server:           %AGRI_SERVER_URL%
echo Target RAM Allocation:   %TARGET_RAM_GB% GB RAM
echo Unfrozen Parameters:     100%% (All 86,688,070 Parameters Active)
echo.

:: Activate Python Virtual Environment
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) else if exist "..\venv\Scripts\activate.bat" (
    call ..\venv\Scripts\activate.bat
) else (
    echo [WARNING] venv not detected. Using system python...
)

echo Select Operation:
echo   [1] Continuous Sync from Website and Incremental Retraining (20 GB RAM)
echo   [2] Full-Scale Dataset Retraining from Scratch (20 GB RAM In-Memory Cache)
echo   [3] Weekly Automated Deduplication and Cleanup (Purge stale photos ^> 7 days)
echo.
set /p USER_CHOICE="Enter selection [1-3, Default 1]: "

if "%USER_CHOICE%"=="2" (
    echo.
    echo Launching Full Dataset Retraining with 20 GB RAM Cache and 86.6M Unfrozen Parameters...
    python scripts\2_train_dinov2_indian_20gb_ram.py --target-ram-gb 20.0
) else if "%USER_CHOICE%"=="3" (
    echo.
    echo Running Weekly Automated Deduplication and Cleanup...
    python scripts\weekly_cleanup_and_dedup.py
) else (
    echo.
    echo [1/2] Running Weekly Automated Cleanup and Deduplication...
    python scripts\weekly_cleanup_and_dedup.py

    echo.
    echo [2/2] Fetching Verified Farmer Images from Website and Fine-Tuning...
    python scripts\machine_b_sync_and_train.py
)

echo.
echo =====================================================================
echo  Execution Complete.
echo =====================================================================
pause
