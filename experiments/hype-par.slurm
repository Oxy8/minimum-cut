#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-par
#SBATCH --partition=hype
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=grid-cut-par-%j.log

# Which part of the gain over the AI version comes from the parallel program
# (how the work is split, ordered and communicated) and which from the engine
# that every rank runs on its block. mpi-par is mpi-opt-2 with the AI
# version's engine: every parallel and MPI change of mpi-opt and mpi-opt-2,
# none of the four general ones (see mpi-par/README.md). So
#   ai / par    is the gain of the parallel and MPI changes alone,
#   par / opt2  is the gain of the engine changes on top of them.
# Folder experiments/results/hype-par-JOBID/, one subfolder per part:
#   main    ai, par and opt2 at 1x1 (one rank: no parallelism, only the
#           engine and the code around it), 1x20, 2x40 and 3x60 (and 4x80
#           with sbatch --nodes=4), on the eight inputs (four families, 512
#           and 1000)
#   engine  the four engine changes one at a time, at 1x1 and 1x20: added to
#           par (par+switch, par+onehop, par+gap, par+resets) and taken out of
#           opt2's engine (opt2-switch, ...: mpi-par with GRID_CUT_ENGINE=opt,
#           which is opt2's engine, and one change undone), with par and
#           par-opt (all four on) as the two ends
# Every part has --stats runs, so sweeps, label rounds and the work of the
# engines (tree steps, push steps, gaps) can be compared too. Expect about
# 2 hours. It asks for 3 nodes, so it can start while one node is busy;
# `sbatch --nodes=4` adds 4x80.
#
# Runs that hang: every run gets TIMEOUT seconds, and a run that fails is tried
# again up to RETRIES times (failed attempts stay in runs.csv). Every MPI run
# has experiments/hang/libwhere.so preloaded, so a run that times out reports
# where each rank waits (diagnostics/ of the part's folder).
#
# Submit from the repository root:
#   sbatch experiments/hype-par.slurm                  # 3 nodes
#   sbatch --nodes=4 experiments/hype-par.slurm        # 4 nodes, adds 4x80
#   PARTS=engine sbatch --time=02:00:00 experiments/hype-par.slurm
#   python3 experiments/report.py experiments/results/hype-par-JOB/main --baseline ai
#   python3 experiments/report.py experiments/results/hype-par-JOB/engine --baseline par
# Extra arguments go to every run of experiments/benchmark.py, after the
# part's own (so --sizes 256x256 --families noise makes a quick check).
# Environment variables:
#   PARTS       the parts to run, in order (default: main engine)
#   CONFIGS     configurations of the main part (default 1x1 1x20, then
#               NODESx(20 NODES) for every node count of the job: 2x40 3x60)
#   RETRIES     further attempts of a failed run (default 2)
#   TIMEOUT     per run, in seconds (default 120)
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#   SRUN_EXTRA  further srun options

set -uo pipefail  # no -e: a part with failed runs does not stop the others
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
PARTS=${PARTS:-main engine}
if [[ -z ${CONFIGS:-} ]]; then
    CONFIGS="1x1 1x20"
    for ((n = 2; n <= ${SLURM_JOB_NUM_NODES:-3}; ++n)); do CONFIGS+=" ${n}x$((20 * n))"; done
fi
unset OMP_WAIT_POLICY GOMP_SPINCOUNT GRID_CUT_ENGINE GRID_CUT_AI_SWITCH GRID_CUT_ONE_HOP GRID_CUT_AI_GAP \
    GRID_CUT_AI_RESETS

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt-2 mpi-par || exit 1
mkdir -p experiments/hang/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp || exit 1

ai=mpi/build/grid_cut_mpi
par=mpi-par/build/grid_cut_mpi_par
opt2=mpi-opt-2/build/grid_cut_mpi_opt2
output="experiments/results/hype-par-${SLURM_JOB_ID}"
extra=("$@")

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# par and opt2 pin themselves, the AI version does not.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
common=(
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}"
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores"
    --sizes 512x512 1000x1000 --stats
    --retries "${RETRIES:-2}" --timeout "${TIMEOUT:-120}" --diagnose experiments/hang/build/libwhere.so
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
    main)
        # shellcheck disable=SC2086
        run main --program ai=$ai --program par=$par --program opt2=$opt2 --baseline ai --configs $CONFIGS ;;
    engine)
        engine=(--program par=$par --program par-opt=$par --env par-opt:GRID_CUT_ENGINE=opt)
        for change in switch:GRID_CUT_AI_SWITCH=0:GRID_CUT_AI_SWITCH=1 onehop:GRID_CUT_ONE_HOP=1:GRID_CUT_ONE_HOP=0 \
                      gap:GRID_CUT_AI_GAP=0:GRID_CUT_AI_GAP=1 resets:GRID_CUT_AI_RESETS=0:GRID_CUT_AI_RESETS=1; do
            IFS=: read -r name on off <<< "$change"
            engine+=(--program "par+$name=$par" --env "par+$name:$on"
                     --program "opt2-$name=$par" --env "opt2-$name:GRID_CUT_ENGINE=opt" --env "opt2-$name:$off")
        done
        run engine "${engine[@]}" --baseline par --no-reference --configs 1x1 1x20 ;;
    *)
        echo "unknown part: $part (expected main or engine)"
        status=1 ;;
    esac
done
exit $status
