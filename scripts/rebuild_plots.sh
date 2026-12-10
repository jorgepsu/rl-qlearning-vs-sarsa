#!/usr/bin/env bash
# Rebuild learning-curve, path, and policy PNGs from committed npz files.
#
#   bash scripts/rebuild_plots.sh
#   bash scripts/rebuild_plots.sh results/2026-12-09_172607_gym_cliff_gymnasium
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="$ROOT/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "No .venv yet. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

export MPLBACKEND=Agg

map_from_run_dir() {
  local name map f base
  name="$(basename "$1")"
  if [[ "$name" == [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]_* ]]; then
    map="${name#????-??-??_??????_}"
  else
    f="$(find "$1" -maxdepth 1 -name '*_5_rewards.npz' | head -1)"
    base="$(basename "$f")"
    map="${base%%_eps*}"
  fi
  map="${map%_gymnasium}"
  echo "$map"
}

run_dirs=()
if [[ $# -gt 0 ]]; then
  for arg in "$@"; do
    run_dirs+=("$arg")
  done
else
  while IFS= read -r rewards; do
    run_dirs+=("$(dirname "$rewards")")
  done < <(find results -name '*_5_rewards.npz' -print | sed 's|/[^/]*$||' | sort -u)
fi

if [[ ${#run_dirs[@]} -eq 0 ]]; then
  echo "no results/* dirs with *_5_rewards.npz" >&2
  exit 1
fi

for run_dir in "${run_dirs[@]}"; do
  map="$(map_from_run_dir "$run_dir")"
  echo "plot-only  $run_dir  map=$map"
  "$PY" src/cliff_walking.py --plot-only --run-dir "$run_dir" --map "$map"
done
