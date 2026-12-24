#!/bin/bash
# Merge every database's counts into the three tables and run checks C3 to C10.
# Arguments are passed to scripts/kmer_occupancy_merge.py.
set -euo pipefail
module load python/3.12.1
cd "${SLURM_SUBMIT_DIR:-.}"
python3 scripts/kmer_occupancy_merge.py "$@"
