#!/bin/bash
# Submit the unfinished runs of a grid, GROUP runs per GPU job, jobs spread round-robin over the three accounts.
#   bash scripts/hpc/submit.sh main 6          (from the repository root, in a Jupyter terminal on the cluster)
#   DRY=1 bash scripts/hpc/submit.sh main 6    (print the sbatch lines only)
set -euo pipefail
GRID=${1:-main}
GROUP=${2:-6}
ACCOUNTS=(${ACCOUNTS_OVERRIDE:-cs_gy_6643-2026fa cs_gy_6923-2026fa cs_gy_9223_int3-2026fa})
mkdir -p logs
source .venv/bin/activate
IFS=, read -ra MISSING <<< "$(python scripts/e2_grid.py --grid "$GRID" --missing)"
N=${#MISSING[@]}
[ "$N" -eq 0 ] && { echo "nothing to run"; exit 0; }
JOBS=$(( (N + GROUP - 1) / GROUP ))
for ((j = 0; j < JOBS; j++)); do
  # interleave (stride JOBS) so every job gets a mix of tasks and arms
  idx=()
  for ((k = j; k < N; k += JOBS)); do idx+=("${MISSING[k]}"); done
  IND=$(IFS=,; echo "${idx[*]}")
  ACC=${ACCOUNTS[$((j % ${#ACCOUNTS[@]}))]}
  CMD=(env -u SLURM_GET_USER_ENV sbatch --parsable -A "$ACC" --export=ALL,GRID="$GRID",INDICES="${IND//,/+}"
       --job-name="e2-${GRID}-${j}" --output="logs/e2_${GRID}_${j}_%j.out" scripts/hpc/group.sbatch)
  if [ "${DRY:-0}" = 1 ]; then echo "${CMD[*]}"; continue; fi
  JOB=$("${CMD[@]}" | cut -d';' -f1)
  echo "submitted $JOB on $ACC: $GRID runs $IND"
  python scripts/e2_grid.py --grid "$GRID" --indices "$IND" --lock "$JOB"   # pending runs are not resubmitted
done
