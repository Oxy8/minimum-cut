#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-check5
#SBATCH --partition=hype
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --output=grid-cut-check5-%j.log

# Before the final run: does mpi-opt-5 really get shared memory inside a node
# on Hype, and does it pay? mpi-opt-5 sets OMPI_MCA_pml=ob1 and
# OMPI_MCA_btl=self,vader,tcp itself, before MPI_Init, which no job has tried
# on Hype yet (hype-explain set them in the environment). About 20 minutes on
# 2 nodes. Folder experiments/results/hype-check5-JOBID/:
#   select.txt  per program and shape, the PML Open MPI selects (from
#               OMPI_MCA_pml_base_verbose) and whether the run's result is
#               valid:
#                 ai          Open MPI's own choice: cm expected
#                 opt5        ob1 expected
#                 opt5-cm     GRID_CUT_TRANSPORT=default: cm expected
#                 opt5-vader  1x2 with OMPI_MCA_btl=self,vader, which opt5
#                             keeps: no TCP at all, so a valid result means
#                             the ranks talk through shared memory
#   timing/     benchmark.py: opt2, opt5 and opt5-cm at 1x20 and 2x40 on
#               transit and noise, 512x512 and 1000x1000 (the inputs with the
#               most label rounds), 5 measured runs each and a stats run
# It works if select.txt shows ob1 for opt5 and cm for the other two,
# opt5-vader is valid, and opt5 is faster than opt5-cm at 1x20.
#
# Submit from the repository root:
#   sbatch experiments/hype-check-opt5.slurm
#   cat experiments/results/hype-check5-JOBID/select.txt
#   python3 experiments/report.py experiments/results/hype-check5-JOBID/timing \
#       --baseline opt5-cm --ratio opt5/opt2
# Environment variables: MPI_SETUP, MPI_TYPE (default pmix_v4).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ -z ${MPI_SETUP:-} ]] || source "$MPI_SETUP"
MPI_TYPE=${MPI_TYPE:-pmix_v4}
unset OMPI_MCA_pml OMPI_MCA_btl OMPI_MCA_mtl OMP_WAIT_POLICY GOMP_SPINCOUNT
while read -r variable; do unset "$variable"; done < <(env | sed -n 's/^\(GRID_CUT_[A-Z_]*\)=.*/\1/p')

make all mpi mpi-opt-2 mpi-opt-5 || exit 1
ai=mpi/build/grid_cut_mpi
opt2=mpi-opt-2/build/grid_cut_mpi_opt2
opt5=mpi-opt-5/build/grid_cut_mpi_opt5
output="experiments/results/hype-check5-${SLURM_JOB_ID}"
mkdir -p "$output"
grid=$output/check.grid
python3 sequential/scripts/harness.py generate --width 256 --height 256 --family noise --seed 17 \
    --output "$grid" >/dev/null

# select_check CASE SHAPE BINARY [VAR=VALUE...]: one run with the PML selection
# printed; the selection lines (counted over the ranks) and the check go to
# select.txt.
select_check() {
    local name=$1 shape=$2 binary=$3
    shift 3
    local args=(--nodes=1 --ntasks=2)
    [[ $shape == 2x2 ]] && args=(--nodes=2 --ntasks=2 --ntasks-per-node=1)
    local result=$output/result.txt errors=$output/errors.txt
    srun --mpi="$MPI_TYPE" "${args[@]}" env "$@" OMPI_MCA_pml_base_verbose=10 "$binary" "$grid" \
        > "$result" 2> "$errors"
    local status=$?
    {
        echo "## $name $shape: exit $status, $(python3 sequential/scripts/harness.py check "$grid" "$result" 2>&1 | tail -1)"
        grep -E "selected|best priority" "$errors" | sed 's/^\[[^]]*\] //' | sort | uniq -c
        echo
    } >> "$output/select.txt"
    rm -f "$result" "$errors"
}

echo "=== select: started $(date '+%F %T')"
for shape in 1x2 2x2; do
    select_check ai $shape $ai
    select_check opt5 $shape $opt5
    select_check opt5-cm $shape $opt5 GRID_CUT_TRANSPORT=default
done
select_check opt5-vader 1x2 $opt5 OMPI_MCA_btl=self,vader
rm -f "$grid"
cat "$output/select.txt"

echo "=== timing: started $(date '+%F %T')"
launch="srun --mpi=$MPI_TYPE --nodes={nodes} --ntasks={ranks} --ntasks-per-node={per_node}"
python3 experiments/benchmark.py \
    --launcher "$launch --cpu-bind={bind} --distribution=block:{sockets}" \
    --program opt2=$opt2 --program opt5=$opt5 --program opt5-cm=$opt5 \
    --env opt5-cm:GRID_CUT_TRANSPORT=default \
    --baseline opt5-cm --no-reference --configs 1x20 2x40 \
    --families transit noise --sizes 512x512 1000x1000 --stats \
    --retries 1 --timeout 60 --output "$output/timing" "$@"
status=$?
python3 experiments/report.py "$output/timing" --baseline opt5-cm --ratio opt5/opt2 >/dev/null 2>&1
echo "=== finished $(date '+%F %T')"
exit $status
