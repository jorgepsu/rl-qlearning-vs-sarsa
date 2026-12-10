#!/bin/bash
#SBATCH --job-name=cw-plot
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm-%j-plot.out

set -euo pipefail

cd "$PROJECT_ROOT"
source .venv/bin/activate
export MPLBACKEND=Agg

EPSILONS="$(awk '{print $1}' "$JOBS_FILE" | uniq | xargs)"

python src/cliff_walking.py \
  --plot-only \
  --map "$MAP" \
  --epsilons $EPSILONS \
  --run-dir "$RUN_DIR" \
  --episodes "${EPISODES:-500}" \
  --seeds "${SEEDS:-50}" \
  --max-steps "${MAX_STEPS:-1000}" \
  --alpha "${ALPHA:-0.5}"
