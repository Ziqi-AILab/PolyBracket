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
: "${POLYFID_SEED:?POLYFID_SEED is required}"
: "${POLYFID_WORK_DIR:?POLYFID_WORK_DIR is required}"
: "${POLYFID_CHECKPOINT_DIR:?POLYFID_CHECKPOINT_DIR is required}"
: "${POLYFID_OUTPUT:?POLYFID_OUTPUT is required}"

"${PYTHON_BIN}" -m polyfid.cli downstream external-baseline \
  --dataset "${POLYFID_DATASET}" \
  --split-manifest "${POLYFID_SPLIT_MANIFEST}" \
  --task "${POLYFID_TASK}" \
  --protocol "${POLYFID_PROTOCOL:-group_ood}" \
  --fold "${POLYFID_FOLD:-0}" \
  --seed "${POLYFID_SEED}" \
  --epochs "${POLYFID_EPOCHS:-20}" \
  --patience "${POLYFID_PATIENCE:-5}" \
  --batch-size "${POLYFID_BATCH_SIZE:-32}" \
  --max-length "${POLYFID_MAX_LENGTH:-512}" \
  --num-workers "${POLYFID_NUM_WORKERS:-0}" \
  --work-dir "${POLYFID_WORK_DIR}" \
  --checkpoint-dir "${POLYFID_CHECKPOINT_DIR}" \
  --output "${POLYFID_OUTPUT}"
