#!/usr/bin/env bash
#SBATCH --partition=gpua800
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=3-00:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
cd "${PROJECT_DIR}"

: "${POLYFID_DATASET:?POLYFID_DATASET is required}"
: "${POLYFID_SPLIT_MANIFEST:?POLYFID_SPLIT_MANIFEST is required}"
: "${POLYFID_TASK:?POLYFID_TASK is required}"
: "${POLYFID_PROTOCOL:?POLYFID_PROTOCOL is required}"
: "${POLYFID_OUTPUT:?POLYFID_OUTPUT is required}"

arguments=(
  --method chemprop
  --dataset "${POLYFID_DATASET}"
  --split-manifest "${POLYFID_SPLIT_MANIFEST}"
  --task "${POLYFID_TASK}"
  --protocol "${POLYFID_PROTOCOL}"
  --fold "${POLYFID_FOLD:-0}"
  --task-type "${POLYFID_TASK_TYPE:-regression}"
  --seeds "${POLYFID_SEEDS:-11,22,33}"
  --label-fraction "${POLYFID_LABEL_FRACTION:-1.0}"
  --subsample-id "${POLYFID_SUBSAMPLE_ID:-0}"
  --input-view "${POLYFID_INPUT_VIEW:-structure_only}"
  --epochs "${POLYFID_EPOCHS:-30}"
  --batch-size "${POLYFID_BATCH_SIZE:-50}"
  --num-workers "${POLYFID_NUM_WORKERS:-8}"
  --work-dir "${POLYFID_WORK_DIR:-runs/baselines/chemprop}"
  --output "${POLYFID_OUTPUT}"
)
if [[ -n "${POLYFID_LABEL_COLUMN:-}" ]]; then
  arguments+=(--label-column "${POLYFID_LABEL_COLUMN}")
fi
if [[ -n "${POLYFID_TEXT_COLUMN:-}" ]]; then
  arguments+=(--text-column "${POLYFID_TEXT_COLUMN}")
fi
if [[ -n "${POLYFID_CHECKPOINT_DIR:-}" ]]; then
  arguments+=(--checkpoint-dir "${POLYFID_CHECKPOINT_DIR}")
fi
if [[ -n "${POLYFID_RUN_RECORD:-}" ]]; then
  arguments+=(--run-record "${POLYFID_RUN_RECORD}")
fi

"${PYTHON_BIN}" -m polyfid.cli downstream baseline "${arguments[@]}"
