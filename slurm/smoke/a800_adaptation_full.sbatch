#!/usr/bin/env bash
#SBATCH --job-name=p104-smoke-adapt-full
#SBATCH --partition=gpua800
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/smoke/%x-%j.out
#SBATCH --error=logs/slurm/smoke/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
CHECKPOINT_ROOT="/gpfs/work/che/ziqiwang21/model_verse/paper_104/checkpoints"
BASE_CHECKPOINT="/gpfs/work/che/ziqiwang21/model_verse/chemistry/chemberta_100m_mlm"
DATASET="/gpfs/work/che/ziqiwang21/Dataset/polymer_fidelity/standardized/v1/transpolymer/egc.parquet"
SPLIT_MANIFEST="${PROJECT_DIR}/data/splits/transpolymer_egc.parquet"
SOURCE_CHECKPOINT="${CHECKPOINT_ROOT}/pretraining/A_eqs/seed-42/token-100.pt"
SMOKE_TAG="${SLURM_JOB_ID:-manual}"
OUTPUT_ROOT="${PROJECT_DIR}/runs/smoke/a800/adaptation/full/${SMOKE_TAG}"
CHECKPOINT_RETENTION="${POLYFID_CHECKPOINT_RETENTION:-trainable}"
if [[ "${CHECKPOINT_RETENTION}" == "metadata" ]]; then
  MODEL_OUTPUT="${CHECKPOINT_ROOT}/dev/adaptation_smoke/full/${SMOKE_TAG}.json"
else
  MODEL_OUTPUT="${CHECKPOINT_ROOT}/dev/adaptation_smoke/full/${SMOKE_TAG}.pt"
fi

cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs/slurm/smoke" "${OUTPUT_ROOT}"

"${PYTHON_BIN}" -m polyfid.cli downstream adapt \
  --method full \
  --arm A_eqs \
  --checkpoint "${SOURCE_CHECKPOINT}" \
  --base-checkpoint "${BASE_CHECKPOINT}" \
  --representation-seed 42 \
  --adaptation-seed 11 \
  --dataset "${DATASET}" \
  --split-manifest "${SPLIT_MANIFEST}" \
  --task EGC \
  --protocol group_ood \
  --fold 0 \
  --label-column label \
  --text-column structure_only_text \
  --task-type regression \
  --learning-rate 0.0001 \
  --weight-decay 0.01 \
  --batch-size 32 \
  --max-length 256 \
  --max-epochs 1 \
  --patience 1 \
  --lora-rank 8 \
  --lora-alpha 16.0 \
  --lora-dropout 0.05 \
  --device cuda \
  --output "${OUTPUT_ROOT}/predictions.parquet" \
  --model-output "${MODEL_OUTPUT}" \
  --checkpoint-retention "${CHECKPOINT_RETENTION}" \
  --run-record "${OUTPUT_ROOT}/run_record.json"
