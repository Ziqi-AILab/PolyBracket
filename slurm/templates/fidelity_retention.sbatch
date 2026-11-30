#!/usr/bin/env bash
#SBATCH --partition=gpua800
#SBATCH --gres=gpu:a800:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
cd "${PROJECT_DIR}"

: "${POLYFID_CHECKPOINT:?POLYFID_CHECKPOINT is required}"
: "${POLYFID_METHOD:?POLYFID_METHOD is required}"
: "${POLYFID_REPRESENTATION_SEED:?POLYFID_REPRESENTATION_SEED is required}"
: "${POLYFID_OUTPUT:?POLYFID_OUTPUT is required}"

arguments=(
  --checkpoint "${POLYFID_CHECKPOINT}"
  --method "${POLYFID_METHOD}"
  --representation-seed "${POLYFID_REPRESENTATION_SEED}"
  --split "${POLYFID_SPLIT:-retention}"
  --mask-seed "${POLYFID_MASK_SEED:-10407}"
  --mask-probability "${POLYFID_MASK_PROBABILITY:-0.15}"
  --batch-size "${POLYFID_BATCH_SIZE:-128}"
  --max-length "${POLYFID_MAX_LENGTH:-256}"
  --output "${POLYFID_OUTPUT}"
)
if [[ -n "${POLYFID_DATASET:-}" ]]; then
  arguments+=(--dataset "${POLYFID_DATASET}")
fi
if [[ -n "${POLYFID_BASE_CHECKPOINT:-}" ]]; then
  arguments+=(--base-checkpoint "${POLYFID_BASE_CHECKPOINT}")
fi
if [[ -n "${POLYFID_MAX_ROWS:-}" ]]; then
  arguments+=(--max-rows "${POLYFID_MAX_ROWS}")
fi

"${PYTHON_BIN}" -m polyfid.cli fidelity retention "${arguments[@]}"
