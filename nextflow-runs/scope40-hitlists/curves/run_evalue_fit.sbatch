#!/bin/bash
# One kmerseek 0.5.0 search per array task: fit two numbers to its run E-value on half the
# benchmark queries and check them on the other half (bin/scope40_run_evalue_fit.py).
# Tasks: curves/tasks_run_evalue_fit.tsv (name, pair table). Launch with
# `make run-evalue-fit-sbatch`.
# Memory and time: array 55164952 read the same 24 tables with the same reader and one score
# column, and peaked at 21.5 GB per task, each done in under 5 minutes.
#SBATCH --job-name=scope40_run_evalue_fit
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=30:00
set -euo pipefail
ml python/3.12.1
HERE=${HERE:?set by make run-evalue-fit-sbatch}
OUT=${OUT:?set by make run-evalue-fit-sbatch}
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$HERE/curves/tasks_run_evalue_fit.tsv")
name=$(printf '%s' "$line" | cut -f1)
hits=$(printf '%s' "$line" | cut -f2)
export POLARS_MAX_THREADS=8
"$SCRATCH/venvs/nb275/bin/python" "$HERE/bin/scope40_run_evalue_fit.py" --domains "$OUT/scope_domains.tsv" \
    --queries "$HERE/../../data/tea_scope40_rocx_files/foldseek.rocx" --hits "$hits" --name "$name" \
    --seeds 1,2,3 --outdir "$OUT/run_evalue_fit"
