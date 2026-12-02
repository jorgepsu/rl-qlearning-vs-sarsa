#!/bin/bash
# Run once on a Coeus login node (not a compute node):
#   bash cluster/setup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

need_python() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null
}

PY=""
if command -v module >/dev/null 2>&1; then
  module load python 2>/dev/null || true
fi
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1 && need_python "$cand"; then
    PY="$cand"
    break
  fi
done

if [[ -z "$PY" ]]; then
  MINI="${HOME}/.local/miniforge3"
  if [[ ! -x "${MINI}/bin/python" ]]; then
    echo "System Python is too old for gymnasium. Installing Miniforge in ${MINI}"
    INSTALLER="/tmp/Miniforge3-Linux-x86_64.sh"
    curl -fsSL -o "$INSTALLER" \
      "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash "$INSTALLER" -b -p "$MINI"
  fi
  PY="${MINI}/bin/python"
fi

echo "Using $($PY --version)"
"$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
echo "venv ready: $ROOT/.venv"
