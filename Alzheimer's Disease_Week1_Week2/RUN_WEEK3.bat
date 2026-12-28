@echo off
setlocal
cd /d "%~dp0"
set "MPLCONFIGDIR=%CD%\outputs\.matplotlib"
set "RUNNER=.venv\Scripts\python.exe"
if not exist "%RUNNER%" set "RUNNER=python"

set "PACKAGES=nibabel numpy scipy matplotlib pandas sklearn"
"%RUNNER%" -c "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in sys.argv[1:]))" %PACKAGES%
if not errorlevel 1 goto run

if "%RUNNER%"=="python" (
    python -m venv .venv
    if errorlevel 1 exit /b 1
    set "RUNNER=.venv\Scripts\python.exe"
)
"%RUNNER%" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

:run
"%RUNNER%" -u run_week3.py %*
exit /b %errorlevel%
