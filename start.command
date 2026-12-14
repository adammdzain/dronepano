#!/bin/bash
# DronePano launcher for macOS.
# Double-click this file in Finder. The very first time macOS may block it: right-click it > Open > Open,
# or open Terminal and run:  bash "/path/to/DronePano/start.command"
cd "$(dirname "$0")" || exit 1

pause_exit() { echo; read -r -n1 -p "Press any key to close this window…"; echo; exit "${1:-1}"; }

# Find Python 3.10+ (python.org installer, Homebrew, or pyenv)
PY=""
for c in python3.13 python3.12 python3.11 python3.10 \
         /Library/Frameworks/Python.framework/Versions/Current/bin/python3 \
         /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "DronePano needs Python 3.10 or newer."
  echo "Install it from https://www.python.org/downloads/macos/ (or with Homebrew: brew install python),"
  echo "then double-click start.command again."
  pause_exit 1
fi

# One-time setup (and again whenever requirements.txt changes)
if [ ! -x .venv/bin/python ] || [ requirements.txt -nt .venv/.installed ]; then
  echo "Setting up DronePano (first run downloads about 150 MB of libraries; this takes a few minutes)…"
  "$PY" -m venv .venv || pause_exit 1
  .venv/bin/python -m pip install --upgrade pip --quiet
  if ! .venv/bin/python -m pip install -r requirements.txt; then
    echo "Installing the libraries failed — check your internet connection and try again."
    pause_exit 1
  fi
  touch .venv/.installed
fi
chmod +x "$0" 2>/dev/null

.venv/bin/python app.py "$@"
pause_exit $?
