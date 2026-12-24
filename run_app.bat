@echo off
title TextPrint AI - Streamlit Web Application
cd /d "%~dp0"
set "PYTHONPATH=%CD%"

echo ============================================================
echo   Launching TextPrint AI - AI Model Fingerprinting
echo ============================================================
echo.

if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run "app\app.py" %*
) else (
    where streamlit >nul 2>nul
    if %ERRORLEVEL% EQU 0 (
        streamlit run "app\app.py" %*
    ) else (
        echo [ERROR] Could not find .venv\Scripts\streamlit.exe or global streamlit.
        echo Please set up the virtual environment first:
        echo   py -3.13 -m venv .venv
        echo   .venv\Scripts\pip install -r requirements.txt
        echo.
        pause
        exit /b 1
    )
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Streamlit exited with error code %ERRORLEVEL%.
    pause
)
