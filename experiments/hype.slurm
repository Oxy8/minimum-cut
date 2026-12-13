#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-compare
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --output=grid-cut-compare-%j.log

# Sequential reference, AI MPI version and optimized MPI version on the same
# inputs, every result checked; see experiments/README.md.
#
# Submit from the repository root:
#   sbatch experiments/hype.slurm                       # everything (about 2 h)
#   sbatch experiments/hype.slurm --sizes 256x256       # quick check of the setup
# Extra arguments go to experiments/benchmark.py. Environment variables:
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#   CONFIGS     NODESxRANKS[@block|@cyclic] list (default below)
#   TRACE=1     also one traced run per configuration (PMPI tracer)
#   SRUN_EXTRA  further srun options, e.g. a network or UCX setting
#
# Placement: ranks fill nodes in order (--distribution=block:...), one rank per
# core (--cpu-bind=cores) up to 20 per node, one per hardware thread above.
# "@block" fills the first socket of a node before the second, "@cyclic"
# alternates sockets. The optimized version maps neighbouring blocks to the
# same socket either way; the AI version gives block k to rank k.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
CONFIGS=${CONFIGS:-1x1 1x2 1x4 1x8 1x10 1x20 1x40 2x40 4x80 4x160 1x8@cyclic 1x20@cyclic 2x40@cyclic}

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt
extra=()
if [[ ${TRACE:-0} == 1 ]]; then
    mkdir -p experiments/sim/build
    mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/sim/build/libmpitrace.so experiments/sim/mpitrace.cpp
    extra+=(--trace experiments/sim/build/libmpitrace.so)
fi

# shellcheck disable=SC2086
python3 experiments/benchmark.py \
    --launcher "srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node} --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores" \
    --configs $CONFIGS --stats "${extra[@]}" \
    --output "experiments/results/hype-${SLURM_JOB_ID}" "$@"
