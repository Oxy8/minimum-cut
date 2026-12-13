#!/usr/bin/env bash
#SBATCH --job-name=grid-cut-all-4n
#SBATCH --partition=hype
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=40
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=grid-cut-all-%j.log

# The 4-node part of hype-all-1-2-3nodes.slurm: the same programs and inputs
# on 4x80 and 4x160. It skips the sequential program (REFERENCE=1 times it
# anyway); report.py takes the sequential time from the other part's folder.
#
# Submit from the repository root, once hype-all-1-2-3nodes.slurm is running:
#   sbatch experiments/hype-all-4nodes.slurm

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export CONFIGS=${CONFIGS:-4x80 4x160}
export REFERENCE=${REFERENCE:-0}
exec bash experiments/hype-all-1-2-3nodes.slurm "$@"
