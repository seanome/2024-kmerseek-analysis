#!/bin/bash
# Step 0.8: one job that describes the 31 kmerseek 0.6.0 pair tables (pair_table_ranges.py).
#SBATCH --job-name=scope40_pair_ranges
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=30:00
set -euo pipefail
ml python/3.12.1
D=${D:?set D to docs/scope40-v060-fp-per-query}
export POLARS_MAX_THREADS=8
"$SCRATCH/venvs/nb275/bin/python" "$D/pair_table_ranges.py" "$D/settings.txt" \
    "$SCRATCH/scope/results-scope40-alphabet-ksize-v060/pairs" "$D/pair_table_ranges.tsv"
