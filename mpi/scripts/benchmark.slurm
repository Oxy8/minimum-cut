#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-mpi
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=grid-cut-mpi-%j.log

# Submit from the repository root:  sbatch mpi/scripts/benchmark.slurm
# Extra arguments go to benchmark.py. Environment variables:
#   MPI_SETUP  file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE   srun --mpi plugin (default pmix_v4)
#   CONFIGS    NODESxRANKS list
#   SRUN_EXTRA further srun options, e.g. a network or UCX setting

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
CONFIGS=${CONFIGS:-1x1 1x2 1x4 1x8 1x20 1x40 2x2 2x40 4x4 4x40 4x80}

# PCAD builds only on compute nodes; this script already runs on one.
make all
make mpi

# shellcheck disable=SC2086
python3 mpi/scripts/benchmark.py \
    --launcher "srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --cpu-bind={bind} ${SRUN_EXTRA:-}" \
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores" \
    --configs $CONFIGS \
    --output "mpi/results/hype-${SLURM_JOB_ID}" "$@"
