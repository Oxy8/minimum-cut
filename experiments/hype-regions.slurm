#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-regions
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=grid-cut-regions-%j.log

# How many regions per thread mpi-opt-3 should use, against mpi-opt-2 on the
# same cores (see experiments/README.md):
#   opt2     mpi-opt-2/  MPI only, one block per rank (the baseline here)
#   opt3-k1  mpi-opt-3/  1 region per thread: as many pieces as opt2 has ranks
#   opt3-k2  mpi-opt-3/  2 regions per thread
#   opt3     mpi-opt-3/  4 regions per thread (its default)
# opt3-k1 vs opt2 isolates threads against ranks on an equal cut; opt3 and
# opt3-k2 vs opt3-k1 show what finer regions gain (balancing) or cost (more
# sweeps and label rounds). Region size shrinks as cores grow, so where the
# balance tips is the result. 1x1 is left out: with one thread every variant
# uses a single region. A configuration NODESxCORES gives every program the
# same cores, as in hype-versions.slurm.
#
# Submit from the repository root:
#   CONFIGS="1x4 2x40" sbatch --nodes=2 --time=00:30:00 experiments/hype-regions.slurm \
#       --sizes 256x256 --families noise          # quick check of the setup
#   sbatch experiments/hype-regions.slurm          # everything
# Extra arguments go to experiments/benchmark.py. Environment variables:
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#   CONFIGS     NODESxCORES list (default below)
#   SRUN_EXTRA  further srun options

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
CONFIGS=${CONFIGS:-1x4 1x10 1x20 1x40 2x40 2x80 4x80 4x160}

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi-opt-2 mpi-opt-3

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and opt3 pin themselves. Hybrid ranks ask for a whole socket each.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
# shellcheck disable=SC2086
python3 experiments/benchmark.py \
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --program opt2=mpi-opt-2/build/grid_cut_mpi_opt2 \
    --program opt3-k1=mpi-opt-3/build/grid_cut_mpi_opt3 \
    --program opt3-k2=mpi-opt-3/build/grid_cut_mpi_opt3 \
    --program opt3=mpi-opt-3/build/grid_cut_mpi_opt3 \
    --hybrid opt3-k1 opt3-k2 opt3 \
    --env opt3-k1:GRID_CUT_REGIONS_PER_THREAD=1 \
    --env opt3-k2:GRID_CUT_REGIONS_PER_THREAD=2 \
    --env opt3:GRID_CUT_REGIONS_PER_THREAD=4 \
    --baseline opt2 --no-reference \
    --configs $CONFIGS --sizes 512x512 1000x1000 --stats \
    --output "experiments/results/hype-regions-${SLURM_JOB_ID}" "$@"
