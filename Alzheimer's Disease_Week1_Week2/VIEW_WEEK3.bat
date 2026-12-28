@echo off
setlocal
cd /d "%~dp0"
set "RUNNER=.venv\Scripts\python.exe"
if not exist "%RUNNER%" set "RUNNER=python"
"%RUNNER%" view_week3.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
