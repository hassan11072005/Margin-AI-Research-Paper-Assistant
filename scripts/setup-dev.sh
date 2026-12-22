#!/usr/bin/env bash
# One-time setup for both apps (Python 3.10+, Node 22+ and npm).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x backend/.venv/bin/python ] && [ ! -x backend/.venv/Scripts/python.exe ]; then
  python -m venv backend/.venv
fi
PY=backend/.venv/bin/python
[ -x "$PY" ] || PY=backend/.venv/Scripts/python.exe
"$PY" -m pip install -r backend/requirements-dev.txt
(cd frontend && npm ci)
