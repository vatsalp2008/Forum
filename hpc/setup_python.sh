#!/bin/bash
# One-time Python setup on a compute node (never the login node):
#
#   srun -p short --cpus-per-task=4 --mem=8G --time=00:45:00 bash ~/forum/hpc/setup_python.sh
#
# Builds ~/forum/.venv from the Mac's pinned package versions and runs the tests.
set -euo pipefail
source "${FORUM_DIR:-$HOME/forum}/hpc/env.sh"
module load "$PY_MODULE"
cd "$FORUM_DIR"
python --version
[ -d .venv ] || python -m venv .venv
source .venv/bin/activate
pip install --quiet --upgrade pip
if ! pip install --quiet -r hpc/requirements-lock.txt; then
    echo "== the pinned versions failed on this Python; installing the project's own ranges instead"
    pip install --quiet -e ".[dev]"
fi
pip install --quiet -e . --no-deps
python -m pytest -q 2>&1 | tail -3
