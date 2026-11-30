#!/usr/bin/env bash
#SBATCH --job-name=p104-smoke-transpolymer
#SBATCH --partition=gpua800
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/smoke/%x-%j.out
#SBATCH --error=logs/slurm/smoke/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
DATASET="/gpfs/work/che/ziqiwang21/Dataset/polymer_fidelity/standardized/v1/transpolymer/egc.parquet"
SPLIT="${PROJECT_DIR}/data/splits/transpolymer_egc.parquet"
SMOKE_TAG="${SLURM_JOB_ID:-manual}"
WORK="${PROJECT_DIR}/runs/smoke/external_reference/transpolymer/egc/fold-0/${SMOKE_TAG}"
CHECKPOINT="/gpfs/work/che/ziqiwang21/model_verse/paper_104/checkpoints/dev/external_smoke/transpolymer/egc/fold-0/${SMOKE_TAG}"
OUTPUT="${PROJECT_DIR}/results/predictions/smoke/external_reference/transpolymer/egc/fold-0/${SMOKE_TAG}/predictions.parquet"
CHECKPOINT_RETENTION="${POLYFID_CHECKPOINT_RETENTION:-trainable}"

cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs/slurm/smoke"

"${PYTHON_BIN}" -m polyfid.cli downstream external-baseline \
  --baseline transpolymer --dataset "${DATASET}" --split-manifest "${SPLIT}" \
  --task Egc --protocol group_ood --fold 0 --seed 11 \
  --epochs 1 --patience 1 --batch-size 32 --max-length 512 --num-workers 0 \
  --checkpoint-retention "${CHECKPOINT_RETENTION}" \
  --work-dir "${WORK}" --checkpoint-dir "${CHECKPOINT}" --output "${OUTPUT}"

echo "TransPolymer smoke completed"
echo "run_record=${WORK}/run/run.json"
echo "predictions=${OUTPUT}"
du -sh "${CHECKPOINT}" "${WORK}" "${OUTPUT}"
