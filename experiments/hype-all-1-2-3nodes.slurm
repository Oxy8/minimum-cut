#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-all
#SBATCH --partition=hype
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=10:00:00
#SBATCH --output=grid-cut-all-%j.log

# hype-versions.slurm and hype-regions.slurm in one job, on up to 3 nodes:
#   sequential  sequential/   the reference, for speedups (REFERENCE=0 skips it)
#   ai          mpi/          as generated
#   opt         mpi-opt/      the optimized MPI version
#   opt2        mpi-opt-2/    opt + every rank pins itself to cores
#   opt3        mpi-opt-3/    opt2 + OpenMP, 4 regions per thread (its default)
#   opt3-k1     mpi-opt-3/    1 region per thread
#   opt3-k2     mpi-opt-3/    2 regions per thread
# A configuration NODESxCORES gives every program the same cores: 1x20 is 20
# ranks for ai, opt and opt2, and 2 ranks x 10 threads for the opt3 variants.
# The 4-node configurations are a separate job, hype-all-4nodes.slurm, so this
# one can run while a fourth node is busy; report.py joins the two folders.
#
# Submit from the repository root:
#   sbatch experiments/hype-all-1-2-3nodes.slurm              # 1x1 to 3x120
#   sbatch experiments/hype-all-4nodes.slurm       # 4x80 and 4x160, later
#   python3 experiments/report.py experiments/results/hype-all-JOB1 \
#       experiments/results/hype-all-JOB2 --ratio opt2/opt --ratio opt3/opt2 \
#       --ratio opt3-k1/opt2 --ratio opt3/opt3-k1 --ratio opt3-k2/opt3-k1
# Extra arguments go to experiments/benchmark.py. Environment variables:
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#   CONFIGS     NODESxCORES list (default below)
#   REFERENCE=0 skip the sequential program
#   SRUN_EXTRA  further srun options

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
CONFIGS=${CONFIGS:-1x1 1x4 1x10 1x20 1x40 2x40 2x80 3x60 3x120}

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt mpi-opt-2 mpi-opt-3

reference=()
[[ ${REFERENCE:-1} == 0 ]] && reference=(--no-reference)

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and opt3 pin themselves. Hybrid ranks ask for a whole socket each.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
# shellcheck disable=SC2086
python3 experiments/benchmark.py \
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores" \
    --program ai=mpi/build/grid_cut_mpi \
    --program opt=mpi-opt/build/grid_cut_mpi_opt \
    --program opt2=mpi-opt-2/build/grid_cut_mpi_opt2 \
    --program opt3=mpi-opt-3/build/grid_cut_mpi_opt3 \
    --program opt3-k1=mpi-opt-3/build/grid_cut_mpi_opt3 \
    --program opt3-k2=mpi-opt-3/build/grid_cut_mpi_opt3 \
    --hybrid opt3 opt3-k1 opt3-k2 \
    --env opt3:GRID_CUT_REGIONS_PER_THREAD=4 \
    --env opt3-k1:GRID_CUT_REGIONS_PER_THREAD=1 \
    --env opt3-k2:GRID_CUT_REGIONS_PER_THREAD=2 \
    "${reference[@]}" --configs $CONFIGS --sizes 512x512 1000x1000 --stats \
    --output "experiments/results/hype-all-${SLURM_JOB_ID}" "$@"
