@echo off
setlocal
cd /d "%~dp0Alzheimer's Disease_Week1_Week2" || exit /b 1
set "MPLCONFIGDIR=%CD%\outputs\.matplotlib"
set "RUNNER=.venv\Scripts\python.exe"
if not exist "%RUNNER%" (
    python -m venv .venv
    if errorlevel 1 goto fail
)
"%RUNNER%" -c "import nibabel,numpy,pandas,sklearn,scipy,matplotlib,PIL,joblib,openpyxl,PyPDF2; from pathlib import Path; any(Path('data/input').rglob('*.xls')) and __import__('xlrd')" >nul 2>&1
if errorlevel 1 (
    "%RUNNER%" -m pip install -r requirements.txt
    if errorlevel 1 goto fail
)
"%RUNNER%" -u run_project.py %*
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="0" exit /b 0
if /i not "%~1"=="--no-open" pause
exit /b %RESULT%

:fail
echo Could not prepare the Python environment. See the error above.
if /i not "%~1"=="--no-open" pause
exit /b 1
