#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-explain
#SBATCH --partition=hype
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=grid-cut-explain-%j.log

# Tests of the explanations the other experiments leave open. Folder
# experiments/results/hype-explain-JOBID/, one subfolder per part.
#
# It asks for 3 nodes, so it can start while one node is busy; the shapes
# follow the job's node count N: FULL is N x 20N (one rank per core on every
# node: 3x60, or 4x80 with sbatch --nodes=4) and MORE is N x 40N (two per
# core: 3x120). Earlier jobs saw the stall in about a quarter of opt2's runs
# at 3x60, half at 3x120 and at 4x80, and the hangs mostly at 4x80; so on 3
# nodes the hang test runs at 3x120 (80 ranks on other nodes than rank 0's,
# against 60 at 4x80), and with 4 nodes at 4x80.
#
#   transport  Is MPI slow inside a node? hype-network measured 22 us for a
#              label round between 2 ranks of one node and 196 us for 20,
#              where shared memory takes a few: messages inside a node may go
#              through TCP. Files:
#                facts.txt     Open MPI's system settings and /dev/shm
#                select-*.txt  which PML and BTLs Open MPI picks (verbose)
#                latency.csv   experiments/latency/rounds.cpp per transport:
#                              default; ob1 (pml ob1, btl self,vader,tcp:
#                              shared memory inside a node); tcp (btl
#                              self,tcp: TCP even inside a node, the slow
#                              case); ucx (pml ucx); mpirun (Open MPI's own
#                              launcher instead of srun) -- each unpinned
#                              and pinned (ROUNDS_PIN=1)
#                solver/       benchmark.py: opt2 and opt3-k1 at 1x20, 2x40
#                              and FULL on transit and noise 1000, with each
#                              transport that ran in latency.csv
#   omp        experiments/latency/omp_loop.cpp: the cost of one OpenMP loop
#              of mpi-opt-3 (10 and 20 threads, 1 and 4 regions per thread)
#              after the master worked alone 0 to 5000 us, with libgomp's
#              default wait policy, active and passive (omp_loop.csv)
#   delay      The 0.2 s collect stall and the hangs of opt2 on all nodes
#              (experiments/explain/repeat.py: variants take turns; per run
#              the stage times, the longest MPI calls of every rank and the
#              change of every node's TCP counters):
#                collect/  segment 512 at FULL, DELAY_RUNS runs each
#                          (default 30) of opt2; opt2 with at most 1, 4 or 16
#                          ranks sending their block to rank 0 at a time
#                          (GRID_CUT_COLLECT_WINDOW); opt2 without pinning
#                          (GRID_CUT_BIND=0); mpi-opt (1 s stalls on Hype);
#                          the AI version; opt2 with fewer senders (N x 5N,
#                          N x 10N) and with more (MORE)
#                big/      the same for segment 1000 (always stalled at
#                          4x80), opt2 and windows 1 and 4, BIG_RUNS runs
#                          (default 15)
#                hang/     segment and noise 512 at HANG_CONFIG (3x120 on 3
#                          nodes, 4x80 on 4), HANG_RUNS runs each (default
#                          60, so 120 per variant: about 6 hangs expected at
#                          hype-network's 5 % at 4x80; fewer may come on 3
#                          nodes, and with none in opt2 the test says
#                          nothing): opt2, opt2 with window 4, opt2 waiting
#                          500 ms after the final barrier
#                          (GRID_CUT_FINISH_SLEEP_MS) and both. These
#                          runs are as in hype-network (no GRID_CUT_STATS, no
#                          WHERE_TIMES: both add work before or after the
#                          final barrier), so a stall shows in the solve
#                          time only
#   profile    opt2 and opt3-k1 (and opt3, 4 regions per thread) at 1x20 and
#              FULL on transit and noise 1000, 3 runs each, with the time of
#              every rank in each kind of MPI call (WHERE_TIMES): where the
#              unexplained part of opt3-k1's time on several nodes goes
#              (about 0.5 s at 4x80)
# Run explain/summarize.py on each repeat.py folder for its report (the job
# does it). Expect about 2 hours.
#
# Submit from the repository root:
#   sbatch experiments/hype-explain.slurm                 # 3 nodes
#   sbatch --nodes=4 experiments/hype-explain.slurm       # 4 nodes: 4x80 as in hype-network
#   PARTS="transport omp" sbatch --time=01:00:00 experiments/hype-explain.slurm
#   python3 experiments/explain/summarize.py experiments/results/hype-explain-JOB/delay/collect
#   python3 experiments/report.py experiments/results/hype-explain-JOB/transport/solver --baseline opt2
# Environment variables:
#   PARTS        the parts to run, in order (default: transport omp delay profile)
#   TRANSPORTS   transports of the transport part (default: default ob1 tcp ucx mpirun)
#   TRANSPORT_CONFIGS  NODESxRANKS of latency.csv (default: 1x2 1x20 2x4 Nx2N FULL)
#   DELAY_RUNS, BIG_RUNS, HANG_RUNS  runs per variant and input (default 30, 15, 60)
#   HANG_CONFIG  NODESxRANKS of the hang test (default: MORE on 3 nodes, FULL on 4)
#   TIMEOUT      per run of the delay and profile parts, in seconds (default 40)
#   MPI_SETUP    file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE     srun --mpi plugin (default pmix_v4)
#
# Results may hold host names; facts.txt and select-*.txt may hold IP
# addresses: check before committing the folder.

set -uo pipefail  # no -e: a part with failed runs does not stop the others
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
PARTS=${PARTS:-transport omp delay profile}
TRANSPORTS=${TRANSPORTS:-default ob1 tcp ucx mpirun}
TIMEOUT=${TIMEOUT:-40}
unset OMP_WAIT_POLICY GOMP_SPINCOUNT OMPI_MCA_pml OMPI_MCA_btl OMPI_MCA_mtl WHERE_TIMES ROUNDS_PIN
unset GRID_CUT_COLLECT_WINDOW GRID_CUT_FINISH_SLEEP_MS GRID_CUT_BIND

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi mpi-opt mpi-opt-2 mpi-opt-3 || exit 1
mkdir -p experiments/hang/build experiments/latency/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp || exit 1
mpicxx -O2 -std=c++17 -o experiments/latency/build/rounds experiments/latency/rounds.cpp || exit 1
g++ -O2 -std=c++17 -fopenmp -o experiments/latency/build/omp_loop experiments/latency/omp_loop.cpp || exit 1

ai=mpi/build/grid_cut_mpi
opt=mpi-opt/build/grid_cut_mpi_opt
opt2=mpi-opt-2/build/grid_cut_mpi_opt2
opt3=mpi-opt-3/build/grid_cut_mpi_opt3
rounds=experiments/latency/build/rounds
omp_loop=experiments/latency/build/omp_loop
where=experiments/hang/build/libwhere.so
output="experiments/results/hype-explain-${SLURM_JOB_ID}"
inputs="$output/inputs"
mkdir -p "$output" "$inputs"
nodes_all=${SLURM_JOB_NUM_NODES:-3}
full="${nodes_all}x$((20 * nodes_all))"   # one rank per core on every node
more="${nodes_all}x$((40 * nodes_all))"   # two per core
fewer="${nodes_all}x$((5 * nodes_all))"
half="${nodes_all}x$((10 * nodes_all))"
if ((nodes_all >= 4)); then HANG_CONFIG=${HANG_CONFIG:-$full}; else HANG_CONFIG=${HANG_CONFIG:-$more}; fi
echo "nodes $nodes_all: full $full, more $more, fewer $fewer and $half, hang test at $HANG_CONFIG"

# The inputs of the delay and profile parts (benchmark.py makes its own).
for spec in segment:512 noise:512 segment:1000 transit:1000 noise:1000; do
    family=${spec%:*}
    size=${spec#*:}
    python3 -c "import sys; from pathlib import Path; sys.path.insert(0, 'sequential/scripts'); import harness
harness.generate_instance($size, $size, '$family', 17).write(Path('$inputs/$family-$size.grid'))" || exit 1
done

# The settings of each transport, as VARIABLE=VALUE words for env.
transport_env() {
    case $1 in
    default | mpirun) ;;
    ob1) echo "OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp" ;;
    tcp) echo "OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,tcp" ;;
    ucx) echo "OMPI_MCA_pml=ucx OMPI_MCA_pml_ucx_tls=any OMPI_MCA_pml_ucx_devices=any" ;;
    esac
}

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and opt3 pin themselves. Hybrid ranks ask for a whole socket.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
launcher="$launch --cpu-bind={bind} --distribution=block:block"
hybrid_launcher="$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:block"
counters="srun --nodes=$nodes_all --ntasks=$nodes_all --ntasks-per-node=1 experiments/explain/netcount.sh"

status=0
repeat() {  # repeat FOLDER ARGUMENTS...: one repeat.py run, then its report
    local folder=$1
    shift
    echo "=== $folder: started $(date '+%F %T')"
    python3 experiments/explain/repeat.py --output "$output/$folder" --launcher "$launcher" \
        --hybrid-launcher "$hybrid_launcher" --counters "$counters" --diagnose "$where" \
        --timeout "$TIMEOUT" "$@" || status=1
    python3 experiments/explain/summarize.py "$output/$folder" > "$output/$folder/report.md" || status=1
    echo "=== $folder: finished $(date '+%F %T')"
}

for part in $PARTS; do
    case $part in
    transport)
        dir="$output/transport"
        mkdir -p "$dir"
        echo "=== transport: started $(date '+%F %T')"
        {
            echo "## ompi_info --path sysconfdir"
            sysconf=$(ompi_info --path sysconfdir 2>/dev/null | awk '{print $NF}')
            echo "$sysconf"
            echo "## openmpi-mca-params.conf (without comments)"
            grep -v -E '^\s*(#|$)' "$sysconf/openmpi-mca-params.conf" 2>/dev/null
            echo "## OMPI_MCA_ and PMIX_MCA_ variables in a task"
            srun --nodes=1 --ntasks=1 env | grep -E '^(OMPI|PMIX)_MCA_' | sort
            echo "## /dev/shm on a node"
            srun --nodes=1 --ntasks=1 df -h /dev/shm
            echo "## srun --mpi=list"
            srun --mpi=list 2>&1
        } > "$dir/facts.txt" 2>&1
        # Which PML, MTL and BTLs are chosen: two ranks on one node, then on two.
        for config in 1x2 2x2; do
            n=${config%x*}
            r=${config#*x}
            timeout 120 srun --mpi="$MPI_TYPE" --nodes="$n" --ntasks="$r" --ntasks-per-node=$((r / n)) \
                env OMPI_MCA_pml_base_verbose=100 OMPI_MCA_mtl_base_verbose=100 OMPI_MCA_btl_base_verbose=100 \
                "$rounds" 10 125 1 > "$dir/select-$config.txt" 2>&1
        done
        file="$dir/latency.csv"
        echo "transport,pinned,ranks,nodes,columns,rows,ints,variant,microseconds_per_round" > "$file"
        for config in ${TRANSPORT_CONFIGS:-1x2 1x20 2x4 ${nodes_all}x$((2 * nodes_all)) $full}; do
            n=${config%x*}
            r=${config#*x}
            for transport in $TRANSPORTS; do
                for pin in 0 1; do
                    # shellcheck disable=SC2046
                    if [[ $transport == mpirun ]]; then
                        command=(mpirun -np "$r" --map-by "ppr:$((r / n)):node" --bind-to none -x ROUNDS_PIN=$pin)
                    else
                        command=(srun --mpi="$MPI_TYPE" --nodes="$n" --ntasks="$r" --ntasks-per-node=$((r / n))
                                 --distribution=block:block env $(transport_env "$transport") ROUNDS_PIN=$pin)
                    fi
                    err="$dir/rounds-$config-$transport-pin$pin.err"
                    ROUNDS_PIN=$pin timeout 300 "${command[@]}" "$rounds" 1000 125 3 2> "$err" |
                        sed "s/^/$transport,$pin,/" | tee -a "$file"
                    [[ -s $err ]] || rm -f "$err"
                done
            done
        done
        # The solvers with every transport that worked between nodes (Nx2N above).
        programs=()
        hybrids=()  # benchmark.py keeps only the last --hybrid: one list for all
        for transport in $TRANSPORTS; do
            [[ $transport == mpirun ]] && continue
            grep -q "^$transport,0,$((2 * nodes_all)),$nodes_all,.*,round," "$file" ||
                { echo "transport $transport: no rounds between nodes, skipped"; continue; }
            suffix=""
            [[ $transport == default ]] || suffix="-$transport"
            programs+=(--program "opt2$suffix=$opt2" --program "opt3-k1$suffix=$opt3"
                       --env "opt3-k1$suffix:GRID_CUT_REGIONS_PER_THREAD=1")
            hybrids+=("opt3-k1$suffix")
            for setting in $(transport_env "$transport"); do
                programs+=(--env "opt2$suffix:$setting" --env "opt3-k1$suffix:$setting")
            done
        done
        python3 experiments/benchmark.py --output "$dir/solver" "${programs[@]}" --hybrid "${hybrids[@]}" \
            --launcher "$launcher" --hybrid-launcher "$hybrid_launcher" \
            --baseline opt2 --no-reference --families transit noise --sizes 1000x1000 \
            --configs 1x20 2x40 "$full" --repeats 5 --warmups 1 --stats --retries 1 --timeout 120 \
            --diagnose "$where" || status=1
        echo "=== transport: finished $(date '+%F %T')" ;;
    omp)
        mkdir -p "$output/omp"
        file="$output/omp/omp_loop.csv"
        echo "policy,threads,regions,gap_microseconds,median_microseconds,p90_microseconds" > "$file"
        for threads in 10 20; do
            for per_thread in 1 4; do
                for policy in default active passive; do
                    setting=()
                    [[ $policy == default ]] || setting=(OMP_WAIT_POLICY=$policy)
                    timeout 300 srun --nodes=1 --ntasks=1 --cpus-per-task=40 env "${setting[@]}" \
                        OMP_NUM_THREADS=$threads OMP_PROC_BIND=close OMP_PLACES=cores \
                        "$omp_loop" 2000 "$per_thread" | sed "s/^/$policy,/" | tee -a "$file"
                done
            done
        done ;;
    delay)
        repeat delay/collect --input "$inputs/segment-512.grid" --runs "${DELAY_RUNS:-30}" \
            --variant opt2 $opt2 "$full" \
            --variant opt2-w1 $opt2 "$full" GRID_CUT_COLLECT_WINDOW=1 \
            --variant opt2-w4 $opt2 "$full" GRID_CUT_COLLECT_WINDOW=4 \
            --variant opt2-w16 $opt2 "$full" GRID_CUT_COLLECT_WINDOW=16 \
            --variant opt2-nobind $opt2 "$full" GRID_CUT_BIND=0 \
            --variant opt $opt "$full" \
            --variant ai $ai "$full" \
            --variant "opt2-$fewer" $opt2 "$fewer" \
            --variant "opt2-$half" $opt2 "$half" \
            --variant "opt2-$more" $opt2 "$more" \
            --where-times
        repeat delay/big --input "$inputs/segment-1000.grid" --runs "${BIG_RUNS:-15}" \
            --variant opt2 $opt2 "$full" \
            --variant opt2-w1 $opt2 "$full" GRID_CUT_COLLECT_WINDOW=1 \
            --variant opt2-w4 $opt2 "$full" GRID_CUT_COLLECT_WINDOW=4 \
            --where-times
        repeat delay/hang --input "$inputs/segment-512.grid" "$inputs/noise-512.grid" --runs "${HANG_RUNS:-60}" \
            --variant opt2 $opt2 "$HANG_CONFIG" \
            --variant opt2-w4 $opt2 "$HANG_CONFIG" GRID_CUT_COLLECT_WINDOW=4 \
            --variant opt2-sleep $opt2 "$HANG_CONFIG" GRID_CUT_FINISH_SLEEP_MS=500 \
            --variant opt2-w4-sleep $opt2 "$HANG_CONFIG" GRID_CUT_COLLECT_WINDOW=4 GRID_CUT_FINISH_SLEEP_MS=500 \
            --no-stats ;;
    profile)
        repeat profile --input "$inputs/transit-1000.grid" "$inputs/noise-1000.grid" --runs 3 --check all \
            --variant opt2-1x20 $opt2 1x20 \
            --variant "opt2-$full" $opt2 "$full" \
            --variant opt3-k1-1x20 $opt3 1x20 hybrid GRID_CUT_REGIONS_PER_THREAD=1 \
            --variant "opt3-k1-$full" $opt3 "$full" hybrid GRID_CUT_REGIONS_PER_THREAD=1 \
            --variant "opt3-$full" $opt3 "$full" hybrid \
            --where-times ;;
    *)
        echo "unknown part: $part (expected transport, omp, delay or profile)"
        status=1 ;;
    esac
done
exit $status
