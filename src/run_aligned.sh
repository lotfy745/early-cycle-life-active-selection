#!/usr/bin/env bash
# Runs src/rerun_cnn_aligned.py with Python 3.12 and the packages already installed in .venv.
# Usage, from anywhere:  bash src/run_aligned.sh check|build|full|active|analyze|all
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HELPER="$HOME/venv_baseline"
[ -x "$HELPER/bin/pip" ] || python3 -m venv "$HELPER"
[ -x "$HELPER/bin/uv" ] || "$HELPER/bin/pip" install -q uv
"$HELPER/bin/uv" python install --quiet 3.12
PY="$("$HELPER/bin/uv" python find --managed-python --no-project 3.12)"

PACKAGES="$PWD/.venv/lib/python3.12/site-packages"
[ -d "$PACKAGES/torch" ] || { echo "PyTorch not found in $PACKAGES"; exit 1; }
export PYTHONPATH="$PACKAGES"
export PYTHONDONTWRITEBYTECODE=1

exec "$PY" -u src/rerun_cnn_aligned.py "${1:-check}"
