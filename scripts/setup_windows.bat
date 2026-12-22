@echo off
rem One-time setup for Windows: creates .venv and installs the dependencies.
setlocal
cd /d "%~dp0.."

if exist ".venv\Scripts\python.exe" goto install
if exist ".venv" (
    echo .venv exists but was not made on Windows. Move it away, then run this again.
    exit /b 1
)

set "PY="
for %%V in (3.13 3.12) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo Python 3.13 or 3.12 was not found. Install it with:
    echo     winget install Python.Python.3.13
    echo Then open a new terminal and run this again.
    exit /b 1
)

echo Creating .venv with %PY%
%PY% -m venv .venv || exit /b 1

:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
echo.
echo Setup complete. Run scripts\run_windows.bat after the US market closes.
