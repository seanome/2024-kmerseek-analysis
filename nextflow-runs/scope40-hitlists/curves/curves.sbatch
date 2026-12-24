#!/bin/bash
# One search per array task: per-query scores and the precision-recall curve from its full
# hit list (bin/scope40_curves.py). Tasks: curves/tasks.tsv (name, hits, score column,
# direction, --fix-names). Launch with `make curves-sbatch`, or `make true-pairs-sbatch`
# for curves/tasks_true_pairs.tsv with the list of true pairs each search finds, or
# `make true-pairs-controls-sbatch` for the shuffled-query and reversed-query kmerseek searches, or
# `make ploop-counts-sbatch` for curves/tasks_ploop_counts.tsv with only the running counts
# of true and different-fold hits for the queries of one superfamily.
#SBATCH --job-name=scope40_curves
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2:00:00
set -euo pipefail
ml python/3.12.1
HERE=${HERE:?set by make curves-sbatch}
OUT=${OUT:?set by make curves-sbatch}
# Optional, set by `make true-pairs-sbatch`: TASKS, another task list; EXTRA, more options
# for scope40_curves.py. Optional, set by `make true-pairs-controls-sbatch`: CURVES_OUT, the
# folder the results go to (default $OUT/curves).
TASKS=${TASKS:-$HERE/curves/tasks.tsv}
EXTRA=${EXTRA:-}
CURVES_OUT=${CURVES_OUT:-$OUT/curves}
# Optional, set by `make ploop-counts-sbatch`: QUERY_SF, a superfamily code such as c.37.1,
# passed on as --query-superfamily. It has its own variable because the option and its value
# are two words, and a value with a space was not tested through sbatch --export.
QUERY_SF=${QUERY_SF:-}
line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKS")
name=$(printf '%s' "$line" | cut -f1)
hits=$(printf '%s' "$line" | cut -f2)
score=$(printf '%s' "$line" | cut -f3)
dir=$(printf '%s' "$line" | cut -f4)
fixn=$(printf '%s' "$line" | cut -f5)
export POLARS_MAX_THREADS=8
"$SCRATCH/venvs/nb275/bin/python" "$HERE/bin/scope40_curves.py" --domains "$OUT/scope_domains.tsv" \
    --hits "$hits" --score "$score" $dir $fixn --name "$name" --outdir "$CURVES_OUT" $EXTRA \
    ${QUERY_SF:+--query-superfamily "$QUERY_SF"}
