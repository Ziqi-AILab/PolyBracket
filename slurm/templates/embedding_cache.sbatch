#!/usr/bin/env bash
#SBATCH --partition=gpua800
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
cd "${PROJECT_DIR}"

: "${POLYFID_DATASET:?POLYFID_DATASET is required}"
: "${POLYFID_CHECKPOINT:?POLYFID_CHECKPOINT is required}"
: "${POLYFID_METHOD:?POLYFID_METHOD is required}"
: "${POLYFID_SEED:?POLYFID_SEED is required}"
: "${POLYFID_OUTPUT:?POLYFID_OUTPUT is required}"

arguments=(
  --dataset "${POLYFID_DATASET}"
  --checkpoint "${POLYFID_CHECKPOINT}"
  --method "${POLYFID_METHOD}"
  --seed "${POLYFID_SEED}"
  --text-column "${POLYFID_TEXT_COLUMN:-canonical_text}"
  --input-view "${POLYFID_INPUT_VIEW:-valid}"
  --batch-size "${POLYFID_BATCH_SIZE:-128}"
  --output "${POLYFID_OUTPUT}"
)
if [[ -n "${POLYFID_BASE_CHECKPOINT:-}" ]]; then
  arguments+=(--base-checkpoint "${POLYFID_BASE_CHECKPOINT}")
fi

"${PYTHON_BIN}" -m polyfid.cli embeddings cache "${arguments[@]}"
