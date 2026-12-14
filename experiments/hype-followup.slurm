#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-followup
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=10:00:00
#SBATCH --output=grid-cut-followup-%j.log

# Questions the other experiments leave open (see experiments/README.md). Each
# part is a run of benchmark.py with its own folder in
# experiments/results/hype-followup-JOBID/, cheapest first:
#   encode   opt2 with blocks for other nodes sent compressed (its default) and
#            sent plain (GRID_CUT_ENCODE=never), on 2 and 4 nodes. The stats
#            runs give the distribute and collect stages apart.
#   layout   opt2 at 4x80 on bottleneck and transit: the rule's layout (1x80
#            strips on bottleneck, 8x10 on transit) against forced ones,
#            GRID_CUT_LAYOUT=1x80, 1x40 (40 thicker strips, 40 ranks idle),
#            8x10 and 10x8.
#   wait     opt3 with idle threads spinning (the default) or sleeping at once
#            (OMP_WAIT_POLICY=passive), with one thread per core (1x20, 4x80)
#            and two (1x40, 4x160).
#   pernode  opt3 with one rank per node instead of one per socket, against
#            opt2. hype-all gives opt3 per socket against opt2 on the same
#            configurations, so the two ratios compare.
#   seeds    ai, opt2, opt3 and the sequential reference on other inputs of
#            the four families (seeds 18 and 19; every other experiment uses
#            seed 17).
# A configuration NODESxCORES gives every program the same cores, as in
# hype-versions.slurm. Expect about 5 hours for all parts.
#
# Runs that hang: every run gets TIMEOUT seconds, and a run that fails is tried
# again up to RETRIES times (failed attempts stay in runs.csv). Every MPI run
# has experiments/hang/libwhere.so preloaded, so a run that times out reports
# where each rank waits (diagnostics/ of the part's folder).
#
# Submit from the repository root:
#   sbatch experiments/hype-followup.slurm                   # every part
#   sbatch --dependency=afterany:RETRYJOB experiments/hype-followup.slurm  # after another job
#   PARTS="encode layout" sbatch --time=02:00:00 experiments/hype-followup.slurm
#   python3 experiments/report.py experiments/results/hype-followup-JOB/encode \
#       --baseline opt2                                     # one report per part
# Extra arguments go to every run of experiments/benchmark.py, after the
# part's own (so --sizes 256x256 --families noise makes a quick check).
# Environment variables:
#   PARTS       the parts to run, in order (default: all, as above)
#   SEEDS       seeds of the seeds part (default 18 19)
#   RETRIES     further attempts of a failed run (default 2)
#   TIMEOUT     per run, in seconds (default 300)
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#   SRUN_EXTRA  further srun options

set -uo pipefail  # no -e: a part with failed runs does not stop the others
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
PARTS=${PARTS:-encode layout wait pernode seeds}
SEEDS=${SEEDS:-18 19}
# The wait part sets the wait policy itself; the other runs use the default.
unset OMP_WAIT_POLICY GOMP_SPINCOUNT

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt-2 mpi-opt-3 || exit 1
mkdir -p experiments/hang/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp || exit 1

ai=mpi/build/grid_cut_mpi
opt2=mpi-opt-2/build/grid_cut_mpi_opt2
opt3=mpi-opt-3/build/grid_cut_mpi_opt3
output="experiments/results/hype-followup-${SLURM_JOB_ID}"
extra=("$@")

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and opt3 pin themselves. Hybrid ranks ask for a whole socket (or node).
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
common=(
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}"
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}"
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores"
    --sizes 512x512 1000x1000 --stats
    --retries "${RETRIES:-2}" --timeout "${TIMEOUT:-300}" --diagnose experiments/hang/build/libwhere.so
)

status=0
run() {  # run PART ARGUMENTS...: one benchmark.py run into $output/PART
    local part=$1
    shift
    echo "=== $part: started $(date '+%F %T')"
    python3 experiments/benchmark.py "${common[@]}" "$@" --output "$output/$part" "${extra[@]}" || status=1
    echo "=== $part: finished $(date '+%F %T')"
}

for part in $PARTS; do
    case $part in
    encode)
        run encode --program opt2=$opt2 --program opt2-plain=$opt2 \
            --env opt2-plain:GRID_CUT_ENCODE=never \
            --baseline opt2 --no-reference --configs 2x40 4x80 ;;
    layout)
        run layout --program opt2=$opt2 --program opt2-1x80=$opt2 --program opt2-1x40=$opt2 \
            --program opt2-8x10=$opt2 --program opt2-10x8=$opt2 \
            --env opt2-1x80:GRID_CUT_LAYOUT=1x80 --env opt2-1x40:GRID_CUT_LAYOUT=1x40 \
            --env opt2-8x10:GRID_CUT_LAYOUT=8x10 --env opt2-10x8:GRID_CUT_LAYOUT=10x8 \
            --baseline opt2 --no-reference --families bottleneck transit --configs 4x80 ;;
    wait)
        run wait --program opt3=$opt3 --program opt3-passive=$opt3 --hybrid opt3 opt3-passive \
            --env opt3-passive:OMP_WAIT_POLICY=passive \
            --baseline opt3 --no-reference --configs 1x20 1x40 4x80 4x160 ;;
    pernode)
        run pernode --program opt2=$opt2 --program opt3-node=$opt3 --hybrid opt3-node \
            --hybrid-ranks-per-node 1 --baseline opt2 --no-reference --configs 1x20 2x40 4x80 ;;
    seeds)
        # shellcheck disable=SC2086
        run seeds --program ai=$ai --program opt2=$opt2 --program opt3=$opt3 --hybrid opt3 \
            --seeds $SEEDS --configs 1x20 2x40 4x80 ;;
    *)
        echo "unknown part: $part (expected encode, layout, wait, pernode or seeds)"
        status=1 ;;
    esac
done
exit $status
