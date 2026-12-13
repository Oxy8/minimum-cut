#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-versions
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=grid-cut-versions-%j.log

# The AI version and the three optimized versions on the same inputs, every
# result checked (see experiments/README.md):
#   ai    mpi/        as generated
#   opt   mpi-opt/    the optimized MPI version
#   opt2  mpi-opt-2/  opt + every rank pins itself to cores
#   opt3  mpi-opt-3/  opt2 + OpenMP: one rank per socket, threads over regions
# opt vs ai measures the code changes, opt2 vs opt the pinning, opt3 vs opt2
# MPI + OpenMP against MPI alone. A configuration NODESxCORES gives every
# program the same cores: 1x20 is 20 ranks for ai, opt and opt2, and 2 ranks
# x 10 threads for opt3; 1x40 uses both hardware threads of every core.
#
# Submit from the repository root:
#   CONFIGS="1x4 2x40" sbatch --nodes=2 --time=00:30:00 experiments/hype-versions.slurm \
#       --sizes 256x256 --families noise          # quick check of the setup
#   sbatch experiments/hype-versions.slurm         # everything (3 to 4 hours)
# Extra arguments go to experiments/benchmark.py. Environment variables:
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#   CONFIGS     NODESxCORES list (default below)
#   REFERENCE=1 also time the sequential program (hype.slurm already does)
#   ABLATION=1  also opt3 with 2 regions per thread instead of 4, and opt3
#               without any pinning (GRID_CUT_BIND=0)
#   SRUN_EXTRA  further srun options

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
CONFIGS=${CONFIGS:-1x1 1x4 1x10 1x20 1x40 2x40 2x80 4x80 4x160}

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt mpi-opt-2 mpi-opt-3

programs=(--program ai=mpi/build/grid_cut_mpi
          --program opt=mpi-opt/build/grid_cut_mpi_opt
          --program opt2=mpi-opt-2/build/grid_cut_mpi_opt2
          --program opt3=mpi-opt-3/build/grid_cut_mpi_opt3)
hybrid=(opt3)
settings=()
if [[ ${ABLATION:-0} == 1 ]]; then
    programs+=(--program opt3-k2=mpi-opt-3/build/grid_cut_mpi_opt3
               --program opt3-unpinned=mpi-opt-3/build/grid_cut_mpi_opt3)
    hybrid+=(opt3-k2 opt3-unpinned)
    settings+=(--env opt3-k2:GRID_CUT_REGIONS_PER_THREAD=2 --env opt3-unpinned:GRID_CUT_BIND=0)
fi
reference=(--no-reference)
[[ ${REFERENCE:-0} == 1 ]] && reference=()

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and opt3 pin themselves. Hybrid ranks ask for a whole socket each.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
# shellcheck disable=SC2086
python3 experiments/benchmark.py \
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}" \
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores" \
    "${programs[@]}" --hybrid "${hybrid[@]}" "${settings[@]}" "${reference[@]}" \
    --configs $CONFIGS --sizes 512x512 1000x1000 --stats \
    --output "experiments/results/hype-versions-${SLURM_JOB_ID}" "$@"
