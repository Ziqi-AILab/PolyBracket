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

: "${POLYFID_RELATIONS:?POLYFID_RELATIONS is required}"
: "${POLYFID_DECOY_BANK:?POLYFID_DECOY_BANK is required}"
: "${POLYFID_CHECKPOINT:?POLYFID_CHECKPOINT is required}"
: "${POLYFID_METHOD:?POLYFID_METHOD is required}"
: "${POLYFID_SEED:?POLYFID_SEED is required}"
: "${POLYFID_OUTPUT:?POLYFID_OUTPUT is required}"

arguments=(
  --relations "${POLYFID_RELATIONS}"
  --decoy-bank "${POLYFID_DECOY_BANK}"
  --checkpoint "${POLYFID_CHECKPOINT}"
  --method "${POLYFID_METHOD}"
  --seed "${POLYFID_SEED}"
  --batch-size "${POLYFID_BATCH_SIZE:-128}"
  --max-length "${POLYFID_MAX_LENGTH:-256}"
  --output "${POLYFID_OUTPUT}"
)
if [[ -n "${POLYFID_SUPPLEMENTAL_CONTROLS:-}" ]]; then
  arguments+=(--supplemental-controls "${POLYFID_SUPPLEMENTAL_CONTROLS}")
fi
if [[ -n "${POLYFID_BASE_CHECKPOINT:-}" ]]; then
  arguments+=(--base-checkpoint "${POLYFID_BASE_CHECKPOINT}")
fi

"${PYTHON_BIN}" -m polyfid.cli fidelity evaluate "${arguments[@]}"
