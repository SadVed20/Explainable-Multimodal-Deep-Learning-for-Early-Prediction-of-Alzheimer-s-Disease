@echo off
setlocal
cd /d "%~dp0"
set "MPLCONFIGDIR=%CD%\outputs\.matplotlib"
set "RUNNER=.venv\Scripts\python.exe"
if not exist "%RUNNER%" (
    python -c "from pathlib import Path; import numpy,pandas,sklearn,joblib,matplotlib,PIL,openpyxl; from PyPDF2 import PdfReader; any(Path('data/input').rglob('*.xls')) and __import__('xlrd')" >nul 2>&1
    if not errorlevel 1 (
        set "RUNNER=python"
        goto run
    )
)
if not exist .venv\Scripts\python.exe (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto fail
)
if not exist .venv\report-deps-v2.ok (
    "%RUNNER%" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
    echo installed>.venv\report-deps-v2.ok
)
:run
"%RUNNER%" -u run.py %*
if errorlevel 1 goto fail
echo.
echo Finished. See the report path above and outputs\latest_run.txt for the private run folder.
if /i "%~1"=="--no-open" exit /b 0
pause
exit /b 0
:fail
echo.
echo Run failed. Check the error above. Close any locked PDF before trying again.
if /i "%~1"=="--no-open" exit /b 1
pause
exit /b 1
