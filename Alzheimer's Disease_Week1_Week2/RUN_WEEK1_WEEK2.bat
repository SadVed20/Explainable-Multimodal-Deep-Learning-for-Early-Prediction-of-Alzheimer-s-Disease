@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 goto fail
)
if not exist .venv\report-deps.ok (
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 goto fail
    echo installed>.venv\report-deps.ok
)
.venv\Scripts\python.exe run.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe review.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe verify_archive.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe make_report.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe scan_review.py
if errorlevel 1 goto fail
echo.
echo Finished. See outputs\latest_run.txt for your PDF and private SCAN_REVIEW.html.
pause
exit /b 0
:fail
echo.
echo Run failed. Read the error above and README.md. Do not report completion.
pause
exit /b 1
