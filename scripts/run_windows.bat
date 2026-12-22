@echo off
rem Runs the paper-trading pipeline once on Windows. No real orders are placed.
rem Run it after the US market closes: each day's decision is recorded once.
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Run scripts\setup_windows.bat first.
    exit /b 1
)

".venv\Scripts\python.exe" -u src\run_pipeline.py
exit /b %ERRORLEVEL%
