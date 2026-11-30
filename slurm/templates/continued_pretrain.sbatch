#!/usr/bin/env bash
#SBATCH --partition=gpu4090
#SBATCH --gres=gpu:4090:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
cd "${PROJECT_DIR}"

: "${POLYFID_ARM:?POLYFID_ARM is required}"
: "${POLYFID_SEED:?POLYFID_SEED is required}"
: "${POLYFID_STAGE:?POLYFID_STAGE is required}"
: "${POLYFID_LEARNING_RATE:?POLYFID_LEARNING_RATE is required}"
: "${POLYFID_BOUNDARY_FRACTION:?POLYFID_BOUNDARY_FRACTION is required}"
: "${POLYFID_INTERIOR_FRACTION:?POLYFID_INTERIOR_FRACTION is required}"
: "${POLYFID_OUTPUT_DIR:?POLYFID_OUTPUT_DIR is required}"

mkdir -p "${POLYFID_OUTPUT_DIR}"
"${PYTHON_BIN}" scripts/run_pretraining.py \
  --config configs/pretraining/core.yaml \
  --arms-config configs/pretraining/arms.yaml \
  --arm "${POLYFID_ARM}" \
  --seed "${POLYFID_SEED}" \
  --learning-rate "${POLYFID_LEARNING_RATE}" \
  --boundary-fraction "${POLYFID_BOUNDARY_FRACTION}" \
  --interior-fraction "${POLYFID_INTERIOR_FRACTION}" \
  --resume-existing \
  --stage "${POLYFID_STAGE}" \
  --output-dir "${POLYFID_OUTPUT_DIR}"
