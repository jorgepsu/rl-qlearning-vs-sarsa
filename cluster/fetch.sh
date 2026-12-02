#!/bin/bash
# Copy Coeus results/ into this repo's results/ (same layout as a local run).
#
#   bash cluster/fetch.sh
#   bash cluster/fetch.sh knife_edge
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${COEUS_HOST:-jorgep@login1.coeus.rc.pdx.edu}"
REMOTE="${COEUS_DIR:-~/rl-qlearning-vs-sarsa}"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_psu}"
MAP="${1:-}"

RSYNC_RSH="ssh -A"
if [[ -f "$KEY" ]]; then
  RSYNC_RSH+=" -i $KEY"
fi

mkdir -p "$ROOT/results"
FILTER=()
if [[ -n "$MAP" ]]; then
  FILTER=(--include='latest' --include="*_${MAP}/" --include="*_${MAP}/***" --exclude='*')
fi

rsync -avz -e "$RSYNC_RSH" \
  --exclude 'slurm-*.out' --exclude 'slurm-*.err' \
  "${FILTER[@]}" \
  "${HOST}:${REMOTE}/results/" \
  "$ROOT/results/"

cd "$ROOT/results"
if [[ -L latest ]]; then
  echo "latest -> $(readlink latest)"
fi
