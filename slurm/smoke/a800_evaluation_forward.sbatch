#!/usr/bin/env bash
#SBATCH --job-name=p104-smoke-eval
#SBATCH --partition=gpua800
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs/slurm"

: "${POLYFID_CHECKPOINT:?Set POLYFID_CHECKPOINT to an A0 or A_eqs .pt/final_model checkpoint}"

"${PYTHON_BIN}" scripts/run_a800_evaluation_smoke.py \
  --checkpoint "${POLYFID_CHECKPOINT}" \
  --relations "${POLYFID_SMOKE_RELATIONS:-${PROJECT_DIR}/data/relations/train/smoke_20000/pi1m_triplets.parquet}" \
  --method "${POLYFID_METHOD:-gpu_smoke}" \
  --seed "${POLYFID_SEED:-13}" \
  --batch-size 128
