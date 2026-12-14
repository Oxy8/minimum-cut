#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-retry
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=grid-cut-retry-%j.log

# Reruns the cells that failed in a results folder (experiments/retry.py) with
# the same programs, settings and launch commands, into FOLDER-retry-JOBID.
# Every run is tried up to 1 + RETRIES times, with TIMEOUT seconds each, and
# runs under experiments/hang/libwhere.so: a run that hangs reports where each
# rank waits (diagnostics/ of the new folder).
#
# Submit from the repository root, once the job that made the folder is over:
#   sbatch --dependency=afterany:844908 experiments/hype-retry.slurm experiments/results/hype-all-844908
#   python3 experiments/report.py experiments/results/hype-all-844908 \
#       experiments/results/hype-all-844908-retry-JOBID ...
# To see what it would rerun (on the login node):
#   python3 experiments/retry.py experiments/results/hype-all-844908 --dry-run
# Further arguments go to retry.py (and those it does not know to benchmark.py).
# Environment variables:
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   RETRIES     further attempts of a failed run (default 3)
#   TIMEOUT     per run, in seconds (default 300)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
folder=${1:?usage: sbatch experiments/hype-retry.slurm RESULTS_FOLDER [options]}
folder=${folder%/}
shift

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt mpi-opt-2 mpi-opt-3
mkdir -p experiments/hang/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp

python3 experiments/retry.py "$folder" --output "$folder-retry-${SLURM_JOB_ID}" \
    --retries "${RETRIES:-3}" --timeout "${TIMEOUT:-300}" \
    --diagnose experiments/hang/build/libwhere.so "$@"
