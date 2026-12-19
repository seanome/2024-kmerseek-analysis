#!/bin/bash
# Composition-rule study tables from the 32 searches (composition_search.sbatch). The figure is
# drawn on the laptop from these tables (plot_composition.py), where Arial is installed.
# Submit from the clone's top folder:  sbatch analysis/figure1d-v7/jobs/composition_analyze.sbatch
#SBATCH --job-name=fig1d-comp-analyze
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/users/olgabot/fig1d-v7-lowcomplexity/logs/%x.%j.out
set -euo pipefail
repo=$SLURM_SUBMIT_DIR
BASE=$SCRATCH/scope/results-scope40-v060-release-fig1d
PY=$GROUP_HOME/olgabot/envs/fig1d-lowcomplexity/bin/python
OUT=$BASE/composition-rules/tables
export POLARS_MAX_THREADS=$SLURM_CPUS_PER_TASK
"$PY" "$repo/analysis/figure1d-v7/bin/analyze_composition.py" \
    --searches "$BASE/composition-rules/searches" \
    --domains "$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope_domains.tsv" \
    --queries "$repo/analysis/figure1d-v7/queries_5713.txt" \
    --query-fastas real="$BASE/inputs/queries.real.fa" shuffled_seed1="$BASE/inputs/queries.shuffled_seed1.fa" \
    --target-fasta "$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope40.ids.fa" \
    --labels-dir "$repo/data/figure1d-v7/lowcomplexity/labels" \
    --out "$OUT"
echo "commit $(cd "$repo" && git rev-parse HEAD)" > "$OUT/provenance.txt"
ls -la "$OUT"
