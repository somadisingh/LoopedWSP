#!/bin/bash
# Runs on the 2-core "interactive" partition (fast to get; it only queues jobs). Resubmits unfinished runs of the given grids every 10 minutes (burst sometimes cancels running GPU jobs, and runs
# resume from their last state). Runs held by a queued or running job are skipped, so nothing runs twice.
# Exits when every run is finished; stop early with: touch ~/sharp_watch.STOP
#   env -u SLURM_GET_USER_ENV sbatch -A cs_gy_6643-2026fa --export=ALL,GRIDS="sweep main" scripts/hpc/watch.sbatch
#SBATCH --job-name=sharp-watch
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=1
#SBATCH --mem=1400M
#SBATCH --time=12:00:00
#SBATCH --output=logs/watch_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
unset SLURM_GET_USER_ENV
# If burst cancels this watcher (or its time runs out), submit a fresh one, unless the stop file exists.
respawn() {
  [ -f ~/sharp_watch.STOP ] || sbatch -A "${SLURM_JOB_ACCOUNT}" --export=ALL,GRIDS="${GRIDS}",GROUP="${GROUP:-6}" \
    scripts/hpc/watch.sbatch
  exit 0
}
trap respawn TERM
while true; do
  # jobs held with "user env retrieval failed" never start: cancel them so their runs are resubmitted below
  held=$(squeue -u "$USER" -h -t PD -o "%i %r" | grep -i "held" | awk '{print $1}')
  [ -n "$held" ] && { echo "$(date -u +%H:%M) cancelling held jobs: $held"; scancel $held; sleep 5; }
  [ -f ~/sharp_watch.STOP ] && { echo "stop file, exiting"; exit 0; }
  left=0
  for g in ${GRIDS}; do
    m=$(python scripts/e2_grid.py --grid "$g" --missing)
    if [ -n "$m" ]; then
      left=1
      echo "$(date -u +%H:%M) $g unfinished and not held: $m"
      bash scripts/hpc/submit.sh "$g" "${GROUP:-6}"
    fi
    n=$(python scripts/e2_grid.py --grid "$g" --list | grep -vc " done$" || true)
    [ "$n" -gt 0 ] && left=1
  done
  [ "$left" = 0 ] && { echo "all finished $(date -u)"; exit 0; }
  sleep 600 &
  wait $!
done
