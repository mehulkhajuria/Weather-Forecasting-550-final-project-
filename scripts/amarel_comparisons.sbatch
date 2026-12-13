#!/usr/bin/env bash
#SBATCH --job-name=cs550-compare
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
set -euo pipefail
: "${CS550_COMPARISON_ROOT:?}"
: "${CS550_CODE_DIR:?}"
PYTHON="${CS550_PYTHON:-/scratch/mk2147/cs550-numerical-fix/.venv-gpu/bin/python}"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
MODE="${1:?prepare,fold,models,summary}"
ARGS=(--manifest "$CS550_COMPARISON_ROOT/comparison_manifest.json" --root "$CS550_COMPARISON_ROOT")
if [[ "$MODE" == prepare ]]; then
  ARGS+=(--stage prepare --device cpu --data /scratch/mk2147/cs550-numerical-fix/data/processed/supervised.npz)
elif [[ "$MODE" == fold ]]; then
  ARGS+=(--stage fold --index "${SLURM_ARRAY_TASK_ID:?}" --device cuda)
elif [[ "$MODE" == models ]]; then
  MODELS=(satellite direct overlay)
  ARGS+=(--stage "${MODELS[${SLURM_ARRAY_TASK_ID:?}]}" --device cuda)
elif [[ "$MODE" == summary ]]; then
  ARGS+=(--stage summary --device cuda)
else
  echo "Unknown stage $MODE";exit 1
fi
echo "Stage=$MODE Job=${SLURM_JOB_ID:?} Task=${SLURM_ARRAY_TASK_ID:-none} Node=$(hostname)"
exec "$PYTHON" -W error "$CS550_CODE_DIR/comparison_experiments.py" "${ARGS[@]}"
