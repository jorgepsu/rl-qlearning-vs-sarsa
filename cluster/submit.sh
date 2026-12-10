#!/bin/bash
# Submit one SLURM array task per (epsilon, algorithm) pair, then a plot job.
#
#   bash cluster/setup.sh
#   bash cluster/submit.sh --map jagged_cliff12
#   bash cluster/submit.sh --map gym_cliff --epsilons 0.1 --seeds 50
#   bash cluster/submit.sh jagged_cliff12             # legacy: map then epsilons
#   squeue -u "$USER"
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MAP=""
EPSILONS=()
SEEDS=50
EPISODES=500
MAX_STEPS=1000
ALGORITHM=both
ALPHA=0.5
ENGINE=cliffenv

usage() {
  cat <<'EOF'
Usage: bash cluster/submit.sh [options] [map] [epsilons...]

  --map NAME            map module under src/maps/ (required unless positional)
  --epsilons E [E...]   exploration rates (default: 0 0.05 0.1 0.2 0.3)
  --seeds N             random seeds (default: 50)
  --episodes N          training episodes (default: 500)
  --max-steps N         per-episode step cap; cancel if no G (default: 1000)
  --algorithm NAME      sarsa | q_learning | both (default: both)
  --alpha A             learning rate (default: 0.5)
  --engine NAME         cliffenv (default) | gymnasium (gym_cliff only)
  -h, --help            show this help

Legacy: bash cluster/submit.sh MAP [epsilons...]
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "No .venv yet. Run: bash cluster/setup.sh" >&2
  exit 1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --map)
      MAP="$2"
      shift 2
      ;;
    --epsilons)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        EPSILONS+=("$1")
        shift
      done
      ;;
    --seeds)
      SEEDS="$2"
      shift 2
      ;;
    --episodes)
      EPISODES="$2"
      shift 2
      ;;
    --max-steps)
      MAX_STEPS="$2"
      shift 2
      ;;
    --algorithm)
      ALGORITHM="$2"
      shift 2
      ;;
    --alpha)
      ALPHA="$2"
      shift 2
      ;;
    --engine)
      ENGINE="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      # Legacy: first bare arg is map; remaining bare args are epsilons.
      if [[ -z "$MAP" ]]; then
        MAP="$1"
        shift
      else
        EPSILONS+=("$1")
        shift
      fi
      ;;
  esac
done

if [[ -z "$MAP" ]]; then
  echo "Missing --map (or positional map)." >&2
  usage >&2
  exit 1
fi

case "$ALGORITHM" in
  sarsa|q_learning|both) ;;
  *)
    echo "Invalid --algorithm: $ALGORITHM (use sarsa, q_learning, or both)" >&2
    exit 1
    ;;
esac

if [[ ${#EPSILONS[@]} -eq 0 ]]; then
  EPSILONS=(0 0.05 0.1 0.2 0.3)
fi

case "$ENGINE" in
  cliffenv) ;;
  gymnasium)
    if [[ "$MAP" != "gym_cliff" ]]; then
      echo "--engine gymnasium is only valid with --map gym_cliff" >&2
      exit 1
    fi
    ;;
  *)
    echo "Invalid --engine: $ENGINE (use cliffenv or gymnasium)" >&2
    exit 1
    ;;
esac

ALGOS=()
case "$ALGORITHM" in
  both) ALGOS=(sarsa q_learning) ;;
  sarsa) ALGOS=(sarsa) ;;
  q_learning) ALGOS=(q_learning) ;;
esac

STAMP="$(date +%Y-%m-%d_%H%M%S)"
if [[ "$ENGINE" == "gymnasium" ]]; then
  RUN_DIR="$ROOT/results/${STAMP}_${MAP}_gymnasium"
else
  RUN_DIR="$ROOT/results/${STAMP}_${MAP}"
fi
mkdir -p "$RUN_DIR" "$ROOT/results"
ln -sfn "$(basename "$RUN_DIR")" "$ROOT/results/latest"

JOBS_FILE="$RUN_DIR/jobs.txt"
: > "$JOBS_FILE"
for eps in "${EPSILONS[@]}"; do
  for algo in "${ALGOS[@]}"; do
    printf '%s %s\n' "$eps" "$algo" >> "$JOBS_FILE"
  done
done
N="$(wc -l < "$JOBS_FILE" | tr -d ' ')"
LAST="$((N - 1))"

{
  echo "map=$MAP"
  echo "epsilons=${EPSILONS[*]}"
  echo "episodes=$EPISODES"
  echo "seeds=$SEEDS"
  echo "max_steps=$MAX_STEPS"
  echo "algorithm=$ALGORITHM"
  echo "alpha=$ALPHA"
  echo "engine=$ENGINE"
} > "$RUN_DIR/config.txt"

EXPORT="ALL,PROJECT_ROOT=$ROOT,RUN_DIR=$RUN_DIR,MAP=$MAP,JOBS_FILE=$JOBS_FILE"
EXPORT+=",EPISODES=$EPISODES,SEEDS=$SEEDS,MAX_STEPS=$MAX_STEPS,ALPHA=$ALPHA,ENGINE=$ENGINE"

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
nl -v 0 -w 2 -s ': ' "$JOBS_FILE"
