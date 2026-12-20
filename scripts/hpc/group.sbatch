#!/bin/bash
# One GPU job that runs a group of E2 runs side by side. Submitted by scripts/hpc/submit.sh, which sets
# GRID and INDICES and picks the account. Runs resume and skip themselves, so resubmitting is always safe.
#SBATCH --job-name=sharp-e2
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=03:00:00

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "job ${SLURM_JOB_ID} account ${SLURM_JOB_ACCOUNT:-?} node $(hostname) grid ${GRID} runs ${INDICES} $(date -u)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python scripts/e2_grid.py --grid "${GRID}" --indices "${INDICES}"
echo "done $(date -u)"
