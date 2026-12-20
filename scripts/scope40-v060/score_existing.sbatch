#!/bin/bash
#SBATCH --job-name=scope40-v060-figures
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
ml python/3.12.1
export POLARS_MAX_THREADS="$SLURM_CPUS_PER_TASK"
ROOT="$SCRATCH/scope/scope40-v060-figures"
INPUT="$SCRATCH/scope/results-scope40-alphabet-ksize-v060"
PY="$SCRATCH/venvs/nb275/bin/python"
# The repo holds the scorer and the task list; sbatch runs from a spool copy, so use the submit dir.
# Submit from the repository root, or set REPO to the checkout.
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}
if [[ ! -f "$REPO/docs/scope40-v060/tasks.txt" ]]; then
  echo "REPO=$REPO is not the repository root: submit from the root or set REPO" >&2
  exit 1
fi
mkdir -p "$ROOT/curves"
cp "$REPO/nextflow-runs/scope40-hitlists/bin/scope40_curves.py" "$REPO/docs/scope40-v060/tasks.txt" "$ROOT/"
"$PY" -c 'import polars; print("polars", polars.__version__)'
while IFS= read -r setting; do
  echo "START $(date -Is) $setting"
  score=region_evalue
  direction=--lower-first
  if [[ "$setting" == *.exact ]]; then
    score=jaccard
    direction=--higher-first
  fi
  /usr/bin/time -v "$PY" "$ROOT/scope40_curves.py" \
    --domains "$INPUT/scope_domains.tsv" \
    --hits "$INPUT/pairs/$setting.pairs.parquet" --score "$score" "$direction" \
    --name "kmerseek.$setting" --outdir "$ROOT/curves" --true-pairs-out
  echo "DONE $(date -Is) $setting"
done < "$ROOT/tasks.txt"
