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

: "${POLYFID_ADAPTATION_METHOD:?POLYFID_ADAPTATION_METHOD is required: lora or full}"
: "${POLYFID_ARM:?POLYFID_ARM is required}"
: "${POLYFID_CHECKPOINT:?POLYFID_CHECKPOINT is required}"
: "${POLYFID_REPRESENTATION_SEED:?POLYFID_REPRESENTATION_SEED is required}"
: "${POLYFID_ADAPTATION_SEED:?POLYFID_ADAPTATION_SEED is required}"
: "${POLYFID_DATASET:?POLYFID_DATASET is required}"
: "${POLYFID_SPLIT_MANIFEST:?POLYFID_SPLIT_MANIFEST is required}"
: "${POLYFID_TASK:?POLYFID_TASK is required}"
: "${POLYFID_PROTOCOL:?POLYFID_PROTOCOL is required}"
: "${POLYFID_OUTPUT:?POLYFID_OUTPUT is required}"
: "${POLYFID_MODEL_OUTPUT:?POLYFID_MODEL_OUTPUT is required}"
: "${POLYFID_RUN_RECORD:?POLYFID_RUN_RECORD is required}"

arguments=(
  --method "${POLYFID_ADAPTATION_METHOD}"
  --arm "${POLYFID_ARM}"
  --checkpoint "${POLYFID_CHECKPOINT}"
  --representation-seed "${POLYFID_REPRESENTATION_SEED}"
  --adaptation-seed "${POLYFID_ADAPTATION_SEED}"
  --dataset "${POLYFID_DATASET}"
  --split-manifest "${POLYFID_SPLIT_MANIFEST}"
  --task "${POLYFID_TASK}"
  --protocol "${POLYFID_PROTOCOL}"
  --fold "${POLYFID_FOLD:-0}"
  --task-type "${POLYFID_TASK_TYPE:-regression}"
  --learning-rate "${POLYFID_LEARNING_RATE:-1e-4}"
  --weight-decay "${POLYFID_WEIGHT_DECAY:-0.01}"
  --batch-size "${POLYFID_BATCH_SIZE:-32}"
  --max-length "${POLYFID_MAX_LENGTH:-256}"
  --max-epochs "${POLYFID_MAX_EPOCHS:-100}"
  --patience "${POLYFID_PATIENCE:-15}"
  --lora-rank "${POLYFID_LORA_RANK:-8}"
  --lora-alpha "${POLYFID_LORA_ALPHA:-16.0}"
  --lora-dropout "${POLYFID_LORA_DROPOUT:-0.05}"
  --output "${POLYFID_OUTPUT}"
  --model-output "${POLYFID_MODEL_OUTPUT}"
  --run-record "${POLYFID_RUN_RECORD}"
)
if [[ -n "${POLYFID_LABEL_COLUMN:-}" ]]; then
  arguments+=(--label-column "${POLYFID_LABEL_COLUMN}")
fi
if [[ -n "${POLYFID_TEXT_COLUMN:-}" ]]; then
  arguments+=(--text-column "${POLYFID_TEXT_COLUMN}")
fi
if [[ -n "${POLYFID_BASE_CHECKPOINT:-}" ]]; then
  arguments+=(--base-checkpoint "${POLYFID_BASE_CHECKPOINT}")
fi
if [[ -n "${POLYFID_CHECKPOINT_FRACTION:-}" ]]; then
  arguments+=(--checkpoint-fraction "${POLYFID_CHECKPOINT_FRACTION}")
fi
if [[ -n "${POLYFID_CHECKPOINT_TOKENS:-}" ]]; then
  arguments+=(--checkpoint-tokens "${POLYFID_CHECKPOINT_TOKENS}")
fi

"${PYTHON_BIN}" -m polyfid.cli downstream adapt "${arguments[@]}"
