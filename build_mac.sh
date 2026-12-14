#!/bin/bash
# Builds dist/DronePano.app — a standalone, offline macOS app (Apple Silicon).
# Needs: uv (https://docs.astral.sh/uv/) or Python 3.12. Internet is needed only for this build step.
set -euo pipefail
cd "$(dirname "$0")"

VENV=.venv-build
if [ ! -x "$VENV/bin/python" ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 "$VENV"
  else
    python3.12 -m venv "$VENV"
  fi
fi
if command -v uv >/dev/null; then
  uv pip install --python "$VENV/bin/python" -r requirements.txt pyinstaller pywebview
else
  "$VENV/bin/python" -m pip install -r requirements.txt pyinstaller pywebview
fi

[ -f packaging/DronePano.icns ] || "$VENV/bin/python" packaging/make_icon.py

rm -rf build dist
"$VENV/bin/python" -m PyInstaller --noconfirm --clean --distpath dist --workpath build packaging/DronePano.spec

echo
echo "Self-test of the bundled app:"
dist/DronePano.app/Contents/MacOS/DronePano --selftest
echo
du -sh dist/DronePano.app
echo "Built dist/DronePano.app — drag it into /Applications."
