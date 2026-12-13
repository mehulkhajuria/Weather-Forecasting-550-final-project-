#!/usr/bin/env bash
#SBATCH --job-name=cs550-numerical
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=cs550-numerical-%j.log
# Smoke: default CPU partition. Full run: explicitly supply resources/time to sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the numerical project directory}"
PYTHON="${CS550_PYTHON:-$PWD/.venv/bin/python}"
DATA="${CS550_DATA:-$PWD/data/processed/supervised.npz}"
MODE="${CS550_MODE:-smoke}"
RUN="${CS550_RUN_DIR:-$PWD/data/runs/job-${SLURM_JOB_ID:?}}"
mkdir -p "$RUN"
exec > >(tee -a "$RUN/job.log") 2>&1
date -u
hostname
scontrol show job "$SLURM_JOB_ID" > "$RUN/slurm-job.txt"
"$PYTHON" -m pip freeze > "$RUN/environment.txt"
"$PYTHON" -m pip check
sha256sum "$DATA" | tee "$RUN/dataset.sha256"
if [[ "$MODE" == smoke ]]; then
    SMOKE_DEVICE="${CS550_DEVICE:-cpu}"
    if [[ -z "${CS550_DEVICE:-}" && -n "${SLURM_JOB_GPUS:-}" ]]; then SMOKE_DEVICE=cuda; fi
    "$PYTHON" -W error scripts/train_numerical_fnn_with_validity.py \
        478 479 478 479 "$RUN/model.pt" 10 --diagnostic-overlap --batch-size 1 --data "$DATA" \
        --device "$SMOKE_DEVICE"
    "$PYTHON" -W error scripts/test_inference.py 478 "$RUN/model.pt" --data "$DATA" \
        --reference "$RUN/model.reference.npz" --output "$RUN/reload.json"
elif [[ "$MODE" == full ]]; then
    # Deliberate gate: review a rebuilt dataset before scheduling the actual study.
    : "${CS550_APPROVED_SHA256:?Set the checksum of the reviewed final model-facing NPZ}"
    ACTUAL_SHA=$(sha256sum "$DATA" | cut -d ' ' -f 1)
    [[ "$ACTUAL_SHA" == "$CS550_APPROVED_SHA256" ]] || { echo 'Dataset approval/checksum mismatch'; exit 1; }
    : "${CS550_SPLIT_FILE:?Create and review chronological split JSON first}"
    : "${CS550_EPOCHS:?Set the agreed training budget}"
    : "${CS550_LR:?Set the agreed learning rate}"
    : "${CS550_DEVICE:?Set cpu or cuda for the requested hardware}"
    cp "$CS550_SPLIT_FILE" "$RUN/splits.json"
    "$PYTHON" -W error scripts/train_numerical_fnn_with_validity.py \
        0 1 0 1 "$RUN/model.pt" "$CS550_EPOCHS" --data "$DATA" \
        --split-file "$RUN/splits.json" --device "$CS550_DEVICE" \
        --batch-size "${CS550_BATCH_SIZE:-8}" --lr "$CS550_LR"
    # Test is touched only after validation-selected checkpoint training finishes.
    "$PYTHON" -W error scripts/test_inference.py 0 "$RUN/model.pt" --data "$DATA" \
        --split-file "$RUN/splits.json" --partition validation --device "$CS550_DEVICE" \
        --reference "$RUN/model.reference.npz" --output "$RUN/reload-validation.json"
    "$PYTHON" -W error scripts/test_inference.py 0 "$RUN/model.pt" --data "$DATA" \
        --split-file "$RUN/splits.json" --device "$CS550_DEVICE" --output "$RUN/heldout-test.json" \
        --save-predictions "$RUN/test-predictions.npz"
else
    echo "Unknown CS550_MODE: $MODE" >&2; exit 1
fi
sha256sum "$RUN/model.pt" > "$RUN/checkpoint.sha256"
date -u
