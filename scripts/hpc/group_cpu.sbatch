#!/bin/bash
# One CPU-only job that runs a group of inference runs side by side (E4 controls; float64, no GPU needed).
# Sized for the 24-core CPU partition n2c48m24 (23.5 GB per node); pick the partition at submit time:
#   env -u SLURM_GET_USER_ENV sbatch -p n2c48m24 -A <account> --export=ALL,GRID=e4c,INDICES=21+22+23,THREADS=4 \
#     scripts/hpc/group_cpu.sbatch
#SBATCH --job-name=sharp-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=22000M
#SBATCH --time=06:00:00

set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
export E4C_THREADS=${THREADS:-4} OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
echo "job ${SLURM_JOB_ID} account ${SLURM_JOB_ACCOUNT:-?} partition ${SLURM_JOB_PARTITION:-?} node $(hostname) grid ${GRID} runs ${INDICES} $(date -u)"
python scripts/e2_grid.py --grid "${GRID}" --indices "${INDICES}"
echo "done $(date -u)"
