#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-final
#SBATCH --partition=hype
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=16:00:00
#SBATCH --output=grid-cut-final-%j.log

# The final comparison, for the report: every version on the eight inputs
# (segment, noise, transit, bottleneck; 512x512 and 1000x1000) and every shape
# from one core to every hardware thread of every node of the job.
#   sequential  sequential/   Dinic, the reference for speedups (1x1 only)
#   ai          mpi/          the AI version, as generated
#   opt         mpi-opt/      the optimized MPI version
#   opt2        mpi-opt-2/    opt + every rank pins itself to cores
#   opt3        mpi-opt-3/    opt2 + OpenMP, 4 regions per thread (its default)
#   opt3-k1     mpi-opt-3/    1 region per thread
#   opt4        mpi-opt-4/    opt3 with two-level labels, 4 regions per thread
#   opt4-k1     mpi-opt-4/    1 region per thread
#   par         mpi-par/      opt2 with the AI version's engine: the parallel
#                             and MPI changes alone (ai/par), and the engine
#                             changes on top of them (par/opt2)
#   opt5        mpi-opt-5/    opt2 + paced collect, linger before exit, shared
#                             memory inside a node
# A shape NODESxCORES gives every program the same cores: 1x20 is 20 ranks for
# the MPI programs and 2 ranks x 10 threads for opt3 and opt4. With 3 nodes
# (the default) the shapes are 1x1 1x4 1x10 1x20 1x40 2x40 2x80 3x60 3x120;
# sbatch --nodes=4 adds 4x80 and 4x160.
#
# Folder experiments/results/hype-final-JOBID/, with transport-check.txt (the
# MPI transport Open MPI selects for ai and for opt5) and one subfolder per part:
#   main      the programs above on every shape and input: 1 warmup, 5
#             measured runs, 1 stats run (layout, sweeps, label rounds, work
#             and time per stage), every result checked
#   ablation  what each change of opt5 is worth on its own, on the shapes with
#             MPI between nodes (and 1x20, where only the transport differs):
#               opt5             all three changes
#               opt5-allatonce   every rank sends its result at once (GRID_CUT_COLLECT_WINDOW=0)
#               opt5-nolinger    ranks leave right after the final barrier (GRID_CUT_FINISH_LINGER_MS=0)
#               opt5-cm          Open MPI's own transport, cm (GRID_CUT_TRANSPORT=default)
#               ai, ai-ob1       the AI version with Open MPI's choice and with
#                                ob1 forced: what the transport alone is worth
# Runs that hang: every MPI run gets TIMEOUT seconds and up to RETRIES further
# attempts; failed attempts stay in runs.csv, and with experiments/hang's
# libwhere.so preloaded each rank of a hung run reports where it waits
# (diagnostics/). Hangs per program are part of the result.
#
# Expect about 12 hours on 3 nodes (about 6 s per launch, 6,200 launches) and
# 3.5 hours more for the 4-node shapes. Three ways to submit, from the
# repository root:
#   sbatch experiments/hype-final.slurm                       # 1 to 3 nodes, now
#   MIN_NODES=4 sbatch --nodes=4 --time=06:00:00 experiments/hype-final.slurm
#                                                              # 4x80 and 4x160, later
#   sbatch --nodes=4 --time=20:00:00 experiments/hype-final.slurm
#                                                              # everything in one job
# The first two make two folders; report.py joins them (the 4-node part takes
# its speedups from the other part's sequential times):
#   python3 experiments/report.py experiments/results/hype-final-JOB1/main \
#       experiments/results/hype-final-JOB2/main --baseline ai --ratio opt5/opt2 \
#       --ratio opt2/opt --ratio par/ai --ratio opt2/par --ratio opt3-k1/opt2 --ratio opt4/opt3
#   python3 experiments/report.py experiments/results/hype-final-JOB1/ablation \
#       experiments/results/hype-final-JOB2/ablation --baseline opt5 --ratio ai-ob1/ai
# Extra arguments go to every run of experiments/benchmark.py, after the
# part's own (so --sizes 256x256 --families noise makes a quick check).
# Environment variables:
#   PARTS              the parts to run, in order (default: main ablation)
#   MIN_NODES          only shapes on at least this many nodes (default 1;
#                      the sequential reference needs 1x1, so it runs only then)
#   CONFIGS            shapes of the main part (default: as above)
#   ABLATION_CONFIGS   shapes of the ablation (default 1x20, NODESx(20 NODES)
#                      and NODESx(40 NODES) from 2 nodes on)
#   REFERENCE=0        skip the sequential reference
#   RETRIES            further attempts of a failed run (default 2)
#   TIMEOUT            per MPI run, in seconds (default 60; the slowest
#                      healthy run, ai on 1x1 transit 1000x1000, takes 7 s)
#   REFERENCE_TIMEOUT  per sequential run (default 900; transit 1000x1000 takes 250 s)
#   MPI_SETUP          file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE           srun --mpi plugin (default pmix_v4)
#   SRUN_EXTRA         further srun options

set -uo pipefail  # no -e: a part with failed runs does not stop the others
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
PARTS=${PARTS:-main ablation}
nodes_all=${SLURM_JOB_NUM_NODES:-3}
min_nodes=${MIN_NODES:-1}

# Shapes on at least MIN_NODES nodes.
keep() {
    local shape kept=()
    for shape in "$@"; do
        ((${shape%%x*} >= min_nodes)) && kept+=("$shape")
    done
    echo "${kept[*]}"
}
if [[ -z ${CONFIGS:-} ]]; then
    shapes=(1x1 1x4 1x10 1x20 1x40)
    for ((n = 2; n <= nodes_all; ++n)); do shapes+=("${n}x$((20 * n))" "${n}x$((40 * n))"); done
    CONFIGS=$(keep "${shapes[@]}")
fi
if [[ -z ${ABLATION_CONFIGS:-} ]]; then
    shapes=(1x20)
    for ((n = 2; n <= nodes_all; ++n)); do shapes+=("${n}x$((20 * n))" "${n}x$((40 * n))"); done
    ABLATION_CONFIGS=$(keep "${shapes[@]}")
fi
reference=()
[[ ${REFERENCE:-1} == 0 || " $CONFIGS " != *" 1x1 "* ]] && reference=(--no-reference)

# Nothing from the submitting shell may change a program's behaviour: every
# setting below is given per program.
unset OMP_WAIT_POLICY GOMP_SPINCOUNT OMP_PROC_BIND OMP_PLACES OMPI_MCA_pml OMPI_MCA_btl OMPI_MCA_mtl \
    OMPI_MCA_btl_tcp_if_include OMPI_MCA_btl_tcp_if_exclude
while read -r variable; do unset "$variable"; done < <(env | sed -n 's/^\(GRID_CUT_[A-Z_]*\)=.*/\1/p')

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt mpi-opt-2 mpi-opt-3 mpi-opt-4 mpi-par mpi-opt-5 || exit 1
mkdir -p experiments/hang/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp || exit 1

ai=mpi/build/grid_cut_mpi
opt=mpi-opt/build/grid_cut_mpi_opt
opt2=mpi-opt-2/build/grid_cut_mpi_opt2
opt3=mpi-opt-3/build/grid_cut_mpi_opt3
opt4=mpi-opt-4/build/grid_cut_mpi_opt4
par=mpi-par/build/grid_cut_mpi_par
opt5=mpi-opt-5/build/grid_cut_mpi_opt5
output="experiments/results/hype-final-${SLURM_JOB_ID}"
extra=("$@")

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and later pin themselves, ai and opt do not. Hybrid ranks ask for a
# whole socket each.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
common=(
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}"
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets} ${SRUN_EXTRA:-}"
    --sequential-launcher "srun --nodes=1 --ntasks=1 --cpu-bind=cores"
    --sizes 512x512 1000x1000 --stats
    --retries "${RETRIES:-2}" --timeout "${TIMEOUT:-60}" --reference-timeout "${REFERENCE_TIMEOUT:-900}"
    --diagnose experiments/hang/build/libwhere.so
)

# Which transport Open MPI really uses: opt5 asks for ob1 itself, ai gets
# Open MPI's choice (cm on Hype). One small run of each, on 2 ranks of one
# node and on one rank of each of 2 nodes, prints Open MPI's PML selection
# into transport-check.txt.
mkdir -p "$output"
check=$output/transport-check.txt
python3 sequential/scripts/harness.py generate --width 64 --height 48 --family noise --seed 17 \
    --output "$output/check.grid" >/dev/null
shapes=("--nodes=1 --ntasks=2")
((nodes_all >= 2)) && shapes+=("--nodes=2 --ntasks=2 --ntasks-per-node=1")
for program in ai opt5; do
    for shape in "${shapes[@]}"; do
        echo "## $program: srun $shape" >> "$check"
        # shellcheck disable=SC2086
        srun --mpi="$MPI_TYPE" $shape env OMPI_MCA_pml_base_verbose=10 "${!program}" "$output/check.grid" 2>&1 \
            >/dev/null | grep -E "selected|best priority" | sed 's/^\[[^]]*\] //' | sort | uniq -c >> "$check"
    done
done
rm -f "$output/check.grid"
cat "$check"

status=0
run() {  # run PART ARGUMENTS...: one benchmark.py run into $output/PART
    local part=$1
    shift
    echo "=== $part: started $(date '+%F %T')"
    python3 experiments/benchmark.py "${common[@]}" "$@" --output "$output/$part" "${extra[@]}" || status=1
    echo "=== $part: finished $(date '+%F %T')"
}

echo "main shapes: $CONFIGS"
echo "ablation shapes: $ABLATION_CONFIGS"
for part in $PARTS; do
    case $part in
    main)
        [[ -n $CONFIGS ]] || { echo "main: no shapes on at least $min_nodes nodes"; continue; }
        # shellcheck disable=SC2086
        run main --program ai=$ai --program opt=$opt --program opt2=$opt2 \
            --program opt3=$opt3 --program opt3-k1=$opt3 --program opt4=$opt4 --program opt4-k1=$opt4 \
            --program par=$par --program opt5=$opt5 \
            --hybrid opt3 opt3-k1 opt4 opt4-k1 \
            --env opt3:GRID_CUT_REGIONS_PER_THREAD=4 --env opt3-k1:GRID_CUT_REGIONS_PER_THREAD=1 \
            --env opt4:GRID_CUT_REGIONS_PER_THREAD=4 --env opt4-k1:GRID_CUT_REGIONS_PER_THREAD=1 \
            --baseline ai "${reference[@]}" --configs $CONFIGS ;;
    ablation)
        [[ -n $ABLATION_CONFIGS ]] || { echo "ablation: no shapes on at least $min_nodes nodes"; continue; }
        # shellcheck disable=SC2086
        run ablation --program opt5=$opt5 --program opt5-allatonce=$opt5 --program opt5-nolinger=$opt5 \
            --program opt5-cm=$opt5 --program ai=$ai --program ai-ob1=$ai \
            --env opt5-allatonce:GRID_CUT_COLLECT_WINDOW=0 --env opt5-nolinger:GRID_CUT_FINISH_LINGER_MS=0 \
            --env opt5-cm:GRID_CUT_TRANSPORT=default \
            --env ai-ob1:OMPI_MCA_pml=ob1 --env ai-ob1:OMPI_MCA_btl=self,vader,tcp \
            --baseline opt5 --no-reference --configs $ABLATION_CONFIGS ;;
    *)
        echo "unknown part: $part (expected main or ablation)"
        status=1 ;;
    esac
done

# A first look; the report for the paper joins the folders of both jobs.
for part in $PARTS; do
    [[ -f $output/$part/summary.csv ]] || continue
    baseline=ai
    [[ $part == ablation ]] && baseline=opt5
    python3 experiments/report.py "$output/$part" --baseline $baseline >/dev/null 2>&1 \
        && echo "report: $output/$part/report.md"
done
exit $status
