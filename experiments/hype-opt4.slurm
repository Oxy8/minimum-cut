#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-opt4
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=05:00:00
#SBATCH --output=grid-cut-opt4-%j.log

# mpi-opt-4 (two-level labels: label rounds across ranks only) against
# mpi-opt-3, from 1 to 4 nodes, on the 8 inputs of hype-all:
#   opt3        mpi-opt-3/   4 regions per thread (its default; best on one node)
#   opt3-k1     mpi-opt-3/   1 region per thread (best on 3 and 4 nodes)
#   opt4        mpi-opt-4/   4 regions per thread (its default)
#   opt4-k1     mpi-opt-4/   1 region per thread
#   opt4-sync   mpi-opt-4/   4 per thread, label rounds wait for each reduction
#                            (GRID_CUT_PIPELINE=0)
# On one node mpi-opt-4 runs mpi-opt-3's sweeps, so at 1x20 opt4 must match
# opt3 and opt4-k1 opt3-k1 (a check); two levels start at 2 nodes.
# All are hybrid: one rank per socket, a thread per core (4x160: per hardware
# thread). A configuration NODESxCORES gives every program the same cores, as
# in hype-all. One stats run per cell gives the label rounds across ranks
# (relabel_rounds), inside ranks (inner_rounds) and the time per stage.
# Expect about 2.5 hours.
#
# Submit from the repository root:
#   sbatch experiments/hype-opt4.slurm
#   NET=192.168.30.0/24 sbatch experiments/hype-opt4.slurm   # MPI on the cluster network only
#   python3 experiments/report.py experiments/results/hype-opt4-JOB --baseline opt3-k1 \
#       --ratio opt4/opt3 --ratio opt4-k1/opt4 --ratio opt4/opt4-sync
# Extra arguments go to experiments/benchmark.py. Environment variables:
#   CONFIGS     NODESxCORES list (default below)
#   NET         if set, every run uses only this subnet (OMPI_MCA_btl_tcp_if_include);
#               see hype-network.slurm
#   RETRIES     further attempts of a failed run (default 2)
#   TIMEOUT     per run, in seconds (default 300)
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
CONFIGS=${CONFIGS:-1x20 2x40 3x60 4x80 4x160}
unset OMP_WAIT_POLICY GOMP_SPINCOUNT OMPI_MCA_btl_tcp_if_include OMPI_MCA_btl_tcp_if_exclude
[[ -z ${NET:-} ]] || export OMPI_MCA_btl_tcp_if_include=$NET

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi-opt-3 mpi-opt-4 || exit 1
mkdir -p experiments/hang/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp || exit 1

opt3=mpi-opt-3/build/grid_cut_mpi_opt3
opt4=mpi-opt-4/build/grid_cut_mpi_opt4
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
# shellcheck disable=SC2086
python3 experiments/benchmark.py \
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets}" \
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets}" \
    --program opt3=$opt3 --program opt3-k1=$opt3 \
    --program opt4=$opt4 --program opt4-k1=$opt4 --program opt4-sync=$opt4 \
    --hybrid opt3 opt3-k1 opt4 opt4-k1 opt4-sync \
    --env opt3:GRID_CUT_REGIONS_PER_THREAD=4 --env opt3-k1:GRID_CUT_REGIONS_PER_THREAD=1 \
    --env opt4:GRID_CUT_REGIONS_PER_THREAD=4 --env opt4-k1:GRID_CUT_REGIONS_PER_THREAD=1 \
    --env opt4-sync:GRID_CUT_REGIONS_PER_THREAD=4 --env opt4-sync:GRID_CUT_PIPELINE=0 \
    --baseline opt3-k1 --no-reference --configs $CONFIGS --sizes 512x512 1000x1000 --stats \
    --retries "${RETRIES:-2}" --timeout "${TIMEOUT:-300}" --diagnose experiments/hang/build/libwhere.so \
    --output "experiments/results/hype-opt4-${SLURM_JOB_ID}" "$@"
