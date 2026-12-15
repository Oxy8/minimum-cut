#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-network
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=grid-cut-network-%j.log

# What limits the MPI programs on 3 and 4 nodes. On Hype (hype-all-844908):
#   - about half the opt and opt2 runs on 2 to 4 nodes wait 0.2 s (opt2, ai)
#     or 1 s (opt) in the collect stage, for one block to reach rank 0;
#   - about 0.6 % of them hang at the end, in the final MPI_Ibarrier;
#   - the relabel stage dominates, at about 0.5 ms per label round.
# Each node has two Ethernet networks up: the cluster's (192.168.30.0/24) and
# the campus's. Nothing restricts Open MPI to the first. Every part below runs
# with Open MPI's choice ("default") and restricted to the cluster network
# (OMPI_MCA_btl_tcp_if_include=$NET, "cluster"). Folder:
# experiments/results/hype-network-JOBID/, one subfolder per part:
#   interfaces  the addresses of every node, and Open MPI's TCP log (which
#               addresses it connects to) for one message between two nodes
#   latency     experiments/latency/rounds.cpp: the time of one label round
#               (neighbour exchange + 3-int allreduce) with no solver work,
#               with the ranks of opt2 (1x20 to 4x160) and of opt3 (2 ranks
#               per node), plus a pipelined round (Iallreduce overlapped)
#   network     opt2 at 4x80, REPEATS runs per input (default 30): segment and
#               noise, 512 and 1000. Counts the collect stalls and hangs
#   sweeps      opt2 and opt3 with one region per thread on the 1000x1000
#               transit, noise and bottleneck, at 1x20 (sweeps/1node) and at
#               2x40 and 4x80 (sweeps/nodes). The stats runs have
#               GRID_CUT_SWEEPS=1: the busiest rank's CPU time per sweep, so
#               the relabel stage splits into waiting for that rank and
#               waiting for messages
# Expect about an hour.
#
# Submit from the repository root:
#   sbatch experiments/hype-network.slurm
#   PARTS="interfaces latency" sbatch --time=00:20:00 experiments/hype-network.slurm
#   python3 experiments/report.py experiments/results/hype-network-JOB/network --baseline opt2
#   python3 experiments/report.py experiments/results/hype-network-JOB/sweeps/{1node,nodes} --baseline opt2
# Extra arguments go to the benchmark.py runs (network and sweeps parts).
# Environment variables:
#   PARTS       the parts to run, in order (default: interfaces latency network sweeps)
#   NET         subnet of the cluster network (default 192.168.30.0/24)
#   REPEATS     measured runs per input in the network part (default 30)
#   LATENCY_CONFIGS  NODESxRANKS of the latency part (default: as above)
#   RETRIES     further attempts of a failed run (default 2)
#   TIMEOUT     per run, in seconds (default 120)
#   MPI_SETUP   file to source first (module loads, PATH) for the MPI stack
#   MPI_TYPE    srun --mpi plugin (default pmix_v4)
#
# The interfaces part writes the nodes' IP and MAC addresses to the results:
# remove them before committing the folder (as with metadata.json).

set -uo pipefail  # no -e: a part with failed runs does not stop the others
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
PARTS=${PARTS:-interfaces latency network sweeps}
NET=${NET:-192.168.30.0/24}
REPEATS=${REPEATS:-30}
TIMEOUT=${TIMEOUT:-120}
unset OMP_WAIT_POLICY GOMP_SPINCOUNT OMPI_MCA_btl_tcp_if_include OMPI_MCA_btl_tcp_if_exclude

# PCAD builds only on compute nodes; this script already runs on one.
make all mpi-opt-2 mpi-opt-3 || exit 1
mkdir -p experiments/hang/build experiments/latency/build
mpicxx -O2 -std=c++17 -shared -fPIC -o experiments/hang/build/libwhere.so experiments/hang/where.cpp || exit 1
mpicxx -O2 -std=c++17 -o experiments/latency/build/rounds experiments/latency/rounds.cpp || exit 1

opt2=mpi-opt-2/build/grid_cut_mpi_opt2
opt3=mpi-opt-3/build/grid_cut_mpi_opt3
rounds=experiments/latency/build/rounds
output="experiments/results/hype-network-${SLURM_JOB_ID}"
mkdir -p "$output"
extra=("$@")
cluster="OMPI_MCA_btl_tcp_if_include=$NET"

# Slurm on Hype does not bind tasks to cores (TaskPlugin = task/cgroup);
# opt2 and opt3 pin themselves. Hybrid ranks ask for a whole socket.
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
common=(
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets}"
    --hybrid-launcher "$launch --cpus-per-task={cpus_per_task} --cpu-bind={bind} --distribution=block:{sockets}"
    --no-reference --stats
    --retries "${RETRIES:-2}" --timeout "$TIMEOUT" --diagnose experiments/hang/build/libwhere.so
)

status=0
bench() {  # bench PART ARGUMENTS...: one benchmark.py run into $output/PART
    local part=$1
    shift
    python3 experiments/benchmark.py "${common[@]}" "$@" --output "$output/$part" "${extra[@]}" || status=1
}

for part in $PARTS; do
    echo "=== $part: started $(date '+%F %T')"
    case $part in
    interfaces)
        mkdir -p "$output/interfaces"
        srun --nodes=4 --ntasks=4 --ntasks-per-node=1 bash -c 'echo "== $(hostname)"; ip -br addr; ip route' \
            > "$output/interfaces/addresses.txt" 2>&1
        # One broadcast between two nodes (opt2 without an input stops after
        # it), with the TCP component logging the addresses it connects to.
        for net in default cluster; do
            setting=()
            [[ $net == cluster ]] && setting=("$cluster")
            timeout 60 srun --mpi="$MPI_TYPE" --nodes=2 --ntasks=2 --ntasks-per-node=1 \
                env "${setting[@]}" OMPI_MCA_btl_base_verbose=100 "$opt2" \
                > "$output/interfaces/btl-$net.txt" 2>&1
            echo "btl-$net.txt: exit $? (1 is expected: no input), $(grep -c 'connect' "$output/interfaces/btl-$net.txt") lines on connections"
        done ;;
    latency)
        file="$output/latency.csv"
        echo "network,ranks,nodes,columns,rows,ints,variant,microseconds_per_round" > "$file"
        # NODESxRANKS: opt2's shapes, then opt3's (one rank per socket).
        for config in ${LATENCY_CONFIGS:-1x20 1x40 2x40 3x60 4x80 4x160 1x2 2x4 3x6 4x8}; do
            nodes=${config%x*}
            ranks=${config#*x}
            for net in default cluster; do
                setting=()
                [[ $net == cluster ]] && setting=("$cluster")
                timeout 300 srun --mpi="$MPI_TYPE" --nodes="$nodes" --ntasks="$ranks" \
                    --ntasks-per-node=$((ranks / nodes)) --distribution=block:block \
                    env "${setting[@]}" "$rounds" 1000 125 3 2> "$output/latency-$config-$net.err" |
                    sed "s/^/$net,/" | tee -a "$file"
                [[ -s $output/latency-$config-$net.err ]] || rm -f "$output/latency-$config-$net.err"
            done
        done ;;
    network)
        bench network --program opt2=$opt2 --program opt2-cluster=$opt2 --env "opt2-cluster:$cluster" \
            --baseline opt2 --families segment noise --sizes 512x512 1000x1000 --configs 4x80 \
            --repeats "$REPEATS" --warmups 1 ;;
    sweeps)
        # One node needs no network setting; 2 and 4 nodes get both.
        sweeps=(--env opt3-k1:GRID_CUT_REGIONS_PER_THREAD=1 --env opt2:GRID_CUT_SWEEPS=1
                --env opt3-k1:GRID_CUT_SWEEPS=1 --baseline opt2 --families transit noise bottleneck
                --sizes 1000x1000 --repeats 5 --warmups 1)
        bench sweeps/1node --program opt2=$opt2 --program opt3-k1=$opt3 --hybrid opt3-k1 \
            "${sweeps[@]}" --configs 1x20
        bench sweeps/nodes --program opt2=$opt2 --program opt2-cluster=$opt2 \
            --program opt3-k1=$opt3 --program opt3-k1-cluster=$opt3 --hybrid opt3-k1 opt3-k1-cluster \
            --env "opt2-cluster:$cluster" --env "opt3-k1-cluster:$cluster" \
            --env opt3-k1-cluster:GRID_CUT_REGIONS_PER_THREAD=1 \
            --env opt2-cluster:GRID_CUT_SWEEPS=1 --env opt3-k1-cluster:GRID_CUT_SWEEPS=1 \
            "${sweeps[@]}" --configs 2x40 4x80 ;;
    *)
        echo "unknown part: $part (expected interfaces, latency, network or sweeps)"
        status=1 ;;
    esac
    echo "=== $part: finished $(date '+%F %T')"
done
exit $status
