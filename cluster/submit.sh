#!/bin/bash
# Submit one SLURM array task per (epsilon, algorithm) pair, then a plot job.
#
#   bash cluster/setup.sh                          # once
#   bash cluster/submit.sh knife_edge
#   bash cluster/submit.sh knife_edge 0 0.05 0.1 0.2 0.3
#   bash cluster/submit.sh gym_cliff 0.1
#   squeue -u "$USER"
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ ! -x .venv/bin/python ]]; then
  echo "No .venv yet. Run: bash cluster/setup.sh" >&2
  exit 1
fi

MAP="${1:-knife_edge}"
shift || true
if [[ $# -gt 0 ]]; then
  EPSILONS=("$@")
else
  EPSILONS=(0 0.05 0.1 0.2 0.3)
fi

STAMP="$(date +%Y-%m-%d_%H%M%S)"
RUN_DIR="$ROOT/results/${STAMP}_${MAP}"
mkdir -p "$RUN_DIR" "$ROOT/results"
ln -sfn "$(basename "$RUN_DIR")" "$ROOT/results/latest"

JOBS_FILE="$RUN_DIR/jobs.txt"
: > "$JOBS_FILE"
for eps in "${EPSILONS[@]}"; do
  for algo in sarsa q_learning; do
    printf '%s %s\n' "$eps" "$algo" >> "$JOBS_FILE"
  done
done
N="$(wc -l < "$JOBS_FILE" | tr -d ' ')"
LAST="$((N - 1))"

{
  echo "map=$MAP"
  echo "epsilons=${EPSILONS[*]}"
  echo "episodes=${EPISODES:-500}"
  echo "seeds=${SEEDS:-50}"
  echo "alpha=${ALPHA:-0.5}"
} > "$RUN_DIR/config.txt"

EXPORT="ALL,PROJECT_ROOT=$ROOT,RUN_DIR=$RUN_DIR,MAP=$MAP,JOBS_FILE=$JOBS_FILE"
EXPORT+=",EPISODES=${EPISODES:-500},SEEDS=${SEEDS:-50},ALPHA=${ALPHA:-0.5}"

TRAIN_JOB="$(sbatch --parsable \
  --job-name="cw-${MAP}" \
  --array="0-${LAST}" \
  --output="${RUN_DIR}/slurm-%A_%a.out" \
  --error="${RUN_DIR}/slurm-%A_%a.err" \
  --export="$EXPORT" \
  "$ROOT/cluster/train.sbatch")"
TRAIN_JOB="${TRAIN_JOB%%;*}"

PLOT_JOB="$(sbatch --parsable \
  --job-name="cw-${MAP}-plot" \
  --dependency="afterok:${TRAIN_JOB}" \
  --output="${RUN_DIR}/slurm-%j-plot.out" \
  --error="${RUN_DIR}/slurm-%j-plot.err" \
  --export="$EXPORT" \
  "$ROOT/cluster/plot.sbatch")"
PLOT_JOB="${PLOT_JOB%%;*}"

echo "run dir:  $RUN_DIR"
echo "jobs:     $N  (one per epsilon × algorithm)"
echo "train:    ${TRAIN_JOB}  array 0-${LAST}"
echo "plot:     ${PLOT_JOB}  (after train succeeds)"
echo "queue:    squeue -u $USER"
cat "$JOBS_FILE" | nl -v 0 -w 2 -s ': '
