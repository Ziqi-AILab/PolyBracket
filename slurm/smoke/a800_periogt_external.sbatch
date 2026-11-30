#!/usr/bin/env bash
#SBATCH --job-name=p104-smoke-periogt
#SBATCH --partition=gpua800
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/smoke/%x-%j.out
#SBATCH --error=logs/slurm/smoke/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
DATASET="/gpfs/work/che/ziqiwang21/Dataset/polymer_fidelity/standardized/v1/transpolymer/eea.parquet"
SPLIT="${PROJECT_DIR}/data/splits/transpolymer_eea.parquet"
CACHE="${PROJECT_DIR}/runs/smoke/external_graph/periogt_cache/eea"
SMOKE_TAG="${SLURM_JOB_ID:-manual}"
WORK="${PROJECT_DIR}/runs/smoke/external_graph/periogt/eea/fold-0/seed-11/${SMOKE_TAG}"
CHECKPOINT="/gpfs/work/che/ziqiwang21/model_verse/paper_104/checkpoints/dev/external_smoke/periogt/${SMOKE_TAG}"
OUTPUT="${PROJECT_DIR}/results/predictions/smoke/external_graph/periogt/eea/fold-0/seed-11/${SMOKE_TAG}/predictions.parquet"
CHECKPOINT_RETENTION="${POLYFID_CHECKPOINT_RETENTION:-trainable}"

export DGLBACKEND=pytorch
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs/slurm/smoke"

"${PYTHON_BIN}" -m polyfid.cli downstream external-prepare \
  --dataset "${DATASET}" --split-manifest "${SPLIT}" \
  --task Eea --protocol group_ood --fold 0 \
  --cache-dir "${CACHE}" --preprocess-workers 8

"${PYTHON_BIN}" -m polyfid.cli downstream external-baseline \
  --baseline periogt --dataset "${DATASET}" --split-manifest "${SPLIT}" \
  --task Eea --protocol group_ood --fold 0 --seed 11 \
  --epochs 1 --patience 1 --batch-size 32 --learning-rate 0.0001 \
  --checkpoint-retention "${CHECKPOINT_RETENTION}" \
  --num-workers 0 --cache-dir "${CACHE}" --work-dir "${WORK}" \
  --checkpoint-dir "${CHECKPOINT}" --output "${OUTPUT}"
