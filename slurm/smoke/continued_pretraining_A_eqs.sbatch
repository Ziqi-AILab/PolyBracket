#!/usr/bin/env bash
#SBATCH --job-name=p104-smoke-Aeqs
#SBATCH --partition=gpu4090
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/gpfs/work/che/ziqiwang21/Chem/paper_104}"
PYTHON_BIN="${PROJECT_DIR}/.conda/env/bin/python"
cd "${PROJECT_DIR}"
mkdir -p "${PROJECT_DIR}/logs/slurm"

"${PYTHON_BIN}" scripts/run_4090_pretraining_smoke.py \
  --arm A_eqs \
  --seed 13 \
  --relation-path "${POLYFID_SMOKE_RELATIONS:-${PROJECT_DIR}/data/relations/train/smoke_20000/pi1m_triplets.parquet}"
