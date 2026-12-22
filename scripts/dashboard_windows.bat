@echo off
rem Opens the paper account in a browser at http://localhost:8765.
rem Keep this window open while you use the page.
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Run scripts\setup_windows.bat first.
    exit /b 1
)

".venv\Scripts\python.exe" -u src\dashboard.py %*
exit /b %ERRORLEVEL%
