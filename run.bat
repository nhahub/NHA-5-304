@echo off
setlocal
title Diagnostic tool
REM Starts everything (Windows). Double-click this file.
cd /d "%~dp0backend"

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.12 from python.org, tick "Add to PATH", then run this again.
  pause
  exit /b 1
)

echo ============================================================
echo  Diagnostic tool - starting
echo ============================================================
echo [1/4] Using the Python that is already installed (no separate environment, nothing is downloaded twice).
echo [2/4] Installing only what is missing (packages you already have are skipped)...
python -m pip install -q -r requirements.txt
if errorlevel 1 (
  echo Installing failed. Read the message above and send it to the team.
  pause
  exit /b 1
)
echo [3/4] Checking the breast models (the first time downloads about 410 MB, with a progress bar)...
python download_models.py
echo.
echo [4/4] Starting the server and loading the models...
echo.
echo   Website:   http://127.0.0.1:8000
echo   API docs:  http://127.0.0.1:8000/docs
echo   Status:    http://127.0.0.1:8000/health
echo.
echo The browser opens by itself when everything is ready. Do not close this window.

REM Wait in the background until the server answers, then open the website.
start "" /b powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0backend\wait_open.ps1"

python -m uvicorn main:app
pause
