#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-seq
#SBATCH --partition=hype
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=grid-cut-seq-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository or sequential directory}"
if [[ -d sequential ]]; then
    cd sequential
fi

make
srun --cpu-bind=cores python3 scripts/harness.py benchmark \
    --binary build/grid_cut --build-info build/compiler.txt \
    --sizes 256x256 512x512 1000x1000 --seeds 17 73 \
    --output "results/hype-${SLURM_JOB_ID}" "$@"
