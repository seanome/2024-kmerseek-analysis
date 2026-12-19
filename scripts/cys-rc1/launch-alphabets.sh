#!/bin/bash
set -euo pipefail
: "${SCRATCH:?Run on Sherlock}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
launch=${1:?Provide a fresh launch directory}
history="$SCRATCH/2024-kmerseek-analysis-cys-frameworks/nextflow-runs/cys-frameworks"
python3 "$repo/scripts/prepare_cys_alphabets_rc1.py" --history "$history" --out "$launch"
job=$(sbatch --parsable -p hns,normal --time=2-00:00:00 --cpus-per-task=2 --mem=8G --job-name=cys-rc1-alphabets --output="$launch/head.%j.log" "$repo/scripts/cys-rc1/alphabet-head.sh" "$repo" "$launch")
printf '%s\n' "$job" > "$launch/jobid"
printf 'Full alphabet run submitted: %s\n' "$job"
