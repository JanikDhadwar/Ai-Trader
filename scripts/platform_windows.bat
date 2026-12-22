@echo off
rem Sets up the browser platform on the first run, then starts it.
rem Keep this window open while you use the page.
setlocal
cd /d "%~dp0.."
set "AI_TRADER_REPO=%CD%"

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
    echo Python 3.13 or 3.12 was not found. Install it with:
    echo     winget install Python.Python.3.13
    echo Then open a new terminal and run this again.
    exit /b 1
)

echo Creating .venv with %PY%
%PY% -m venv .venv || exit /b 1

:install
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt -r v28-platform\backend\requirements.txt || exit /b 1

cd v28-platform\backend
"..\..\.venv\Scripts\python.exe" -u run.py %*
exit /b %ERRORLEVEL%
