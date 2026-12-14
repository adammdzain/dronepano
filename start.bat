@echo off
rem DronePano launcher for Windows. Double-click this file.
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && (py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY=py -3")
if not defined PY (
  where python >nul 2>nul && (python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY=python")
)
if not defined PY (
  echo DronePano needs Python 3.10 or newer. Install it from https://www.python.org/downloads/windows/
  echo ^(tick "Add python.exe to PATH"^), then double-click start.bat again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".venv\.installed" goto setup
goto run

:setup
echo Setting up DronePano (first run downloads about 150 MB of libraries; this takes a few minutes)...
%PY% -m venv .venv || (pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Installing the libraries failed. & pause & exit /b 1)
echo ok> ".venv\.installed"

:run
".venv\Scripts\python.exe" app.py %*
pause
