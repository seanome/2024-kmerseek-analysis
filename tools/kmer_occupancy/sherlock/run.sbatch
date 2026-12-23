#!/bin/bash
# Run scripts/kmer_occupancy_run.py inside a job. All arguments are passed through.
# Submitted by scripts/kmer_occupancy_sherlock.py, which sets the resources.
set -euo pipefail
module load python/3.12.1
cd "${SLURM_SUBMIT_DIR:-.}"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} start $(date -u +%FT%TZ)"
python3 scripts/kmer_occupancy_run.py "$@"
echo "done $(date -u +%FT%TZ)"
