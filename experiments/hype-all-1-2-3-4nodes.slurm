#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-all-1234n
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=20:00:00
#SBATCH --output=grid-cut-all-%j.log

# hype-all-1-2-3nodes.slurm and hype-all-4nodes.slurm as one job: every
# configuration from 1x1 to 4x160, with the sequential reference, in a single
# results folder (experiments/results/hype-all-JOBID). For when 4 nodes are
# free; the generous time limit is there so the job cannot be cut short.
#
# Submit from the repository root:
#   sbatch experiments/hype-all-1-2-3-4nodes.slurm
#   python3 experiments/report.py experiments/results/hype-all-JOBID \
#       --ratio opt2/opt --ratio opt3/opt2 --ratio opt3-k1/opt2 \
#       --ratio opt3/opt3-k1 --ratio opt3-k2/opt3-k1

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export CONFIGS=${CONFIGS:-1x1 1x4 1x10 1x20 1x40 2x40 2x80 3x60 3x120 4x80 4x160}
export REFERENCE=${REFERENCE:-1}
exec bash experiments/hype-all-1-2-3nodes.slurm "$@"
