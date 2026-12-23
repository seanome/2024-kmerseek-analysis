#!/bin/bash
# Tables for Figure 1d from the release searches. Run from analysis/figure1d-v7 on Sherlock:
#   sbatch jobs/analyze.sbatch          (SEEDS="1 2 3" by default; OUT names the result folder)
#SBATCH --job-name=fig1d-analyze
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
BASE="$SCRATCH/scope/results-scope40-v060-release-fig1d"
SEEDS="${SEEDS:-1 2 3}"
OUT="${OUT:-$BASE/analysis}"
ml purge; ml python/3.12.1
export POLARS_MAX_THREADS=$SLURM_CPUS_PER_TASK
"$SCRATCH/venvs/nb275/bin/python" bin/analyze.py --searches "$BASE/searches" \
    --domains "$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope_domains.tsv" \
    --queries queries_5713.txt --manifest settings_manifest.json --seeds $SEEDS --out "$OUT"
ls -la "$OUT"
