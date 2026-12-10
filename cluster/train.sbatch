#!/bin/bash
#SBATCH --job-name=cw-train
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=results/slurm-%A_%a.out

set -euo pipefail

cd "$PROJECT_ROOT"
source .venv/bin/activate
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

read -r EPSILON ALGORITHM < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS_FILE")
echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID}: map=${MAP} eps=${EPSILON} algo=${ALGORITHM}"

python src/cliff_walking.py \
  --map "$MAP" \
  --engine "${ENGINE:-cliffenv}" \
  --epsilons "$EPSILON" \
  --algorithm "$ALGORITHM" \
  --run-dir "$RUN_DIR" \
  --episodes "${EPISODES:-500}" \
  --seeds "${SEEDS:-50}" \
  --max-steps "${MAX_STEPS:-1000}" \
  --alpha "${ALPHA:-0.5}"
