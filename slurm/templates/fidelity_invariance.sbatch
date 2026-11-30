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
  --text-column "${POLYFID_TEXT_COLUMN:-canonical_psmiles}"
  --sample-id-column "${POLYFID_SAMPLE_ID_COLUMN:-sample_id}"
  --layers "${POLYFID_LAYERS:-0,3,6,9,12}"
  --randomized-views "${POLYFID_RANDOMIZED_VIEWS:-10}"
  --periodic-views "${POLYFID_PERIODIC_VIEWS:-10}"
  --atom-permutations "${POLYFID_ATOM_PERMUTATIONS:-10}"
  --batch-size "${POLYFID_BATCH_SIZE:-128}"
  --max-length "${POLYFID_MAX_LENGTH:-256}"
  --output "${POLYFID_OUTPUT}"
)
if [[ -n "${POLYFID_BASE_CHECKPOINT:-}" ]]; then
  arguments+=(--base-checkpoint "${POLYFID_BASE_CHECKPOINT}")
fi
if [[ -n "${POLYFID_REFERENCE_CHECKPOINT:-}" ]]; then
  arguments+=(--reference-checkpoint "${POLYFID_REFERENCE_CHECKPOINT}")
fi
if [[ -n "${POLYFID_MAX_ROWS:-}" ]]; then
  arguments+=(--max-rows "${POLYFID_MAX_ROWS}")
fi

"${PYTHON_BIN}" -m polyfid.cli fidelity invariance "${arguments[@]}"
