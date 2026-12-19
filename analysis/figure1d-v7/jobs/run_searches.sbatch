#!/bin/bash
# Nextflow head job for the Figure 1d v7 release searches (main.nf). The head only submits
# and watches Slurm tasks; it never runs on a login node. Run from analysis/figure1d-v7:
#   sbatch --export=ALL,TASKS=tasks_primary.tsv jobs/run_searches.sbatch                 (launch dir runs/)
#   sbatch --export=ALL,TASKS=tasks_extra.tsv,RUN=extra jobs/run_searches.sbatch        (launch dir runs-extra/)
# Each RUN has its own launch dir, so two heads never share a Nextflow cache or lock; the task
# tables are disjoint, so no search runs twice. Resume by submitting the same command again.
# Seeds 2 and 3 come from jobs/make_shuffles.sbatch.
#SBATCH --job-name=fig1d-nf-head
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
: "${TASKS:?TASKS is required}"
RUN="${RUN:+-$RUN}"
CODE=$PWD
BASE="$SCRATCH/scope/results-scope40-v060-release-fig1d"
IN="$BASE/inputs"
SHUF_SRC="$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040/runs/v060-figure-controls-shuffled/work/7f/569e863271c2e2638af224a5ee73fe/scope40.shuffled_k2_seed1.fa"
REAL_SRC="$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040/runs/v060-figure-controls-shuffled/work/20/efde9ff5cc7e22b9537f5347aef30d/scope40.ids.fa"
ml purge; ml python/3.12.1; ml biology nextflow/25.04.7
PY="$SCRATCH/venvs/nb275/bin/python"
mkdir -p "$IN"
# The fixed query FASTAs: the 5,713 benchmark IDs, real and seed-1 dipeptide shuffle.
[ -s "$IN/queries.real.fa" ] || "$PY" bin/subset_fasta.py --fasta "$REAL_SRC" --ids queries_5713.txt --out "$IN/queries.real.fa"
[ -s "$IN/queries.shuffled_seed1.fa" ] || "$PY" bin/subset_fasta.py --fasta "$SHUF_SRC" --ids queries_5713.txt --out "$IN/queries.shuffled_seed1.fa"
md5sum "$SHUF_SRC" "$REAL_SRC" "$IN"/queries.*.fa > "$IN/md5.txt"
{
    printf 'query_set\tfasta\nreal\t%s\n' "$IN/queries.real.fa"
    for seed in 1 2 3; do
        if [ -s "$IN/queries.shuffled_seed$seed.fa" ]; then
            printf 'shuffled_seed%s\t%s\n' $seed "$IN/queries.shuffled_seed$seed.fa"
        fi
    done
} > "$IN/fastas$RUN.tsv"
mkdir -p "$BASE/runs$RUN"; cd "$BASE/runs$RUN"
export NXF_OPTS="-Xms1g -Xmx6g"
nextflow run "$CODE/main.nf" -c "$CODE/nextflow.config" -resume \
    --tasks "$CODE/$TASKS" --fastas "$IN/fastas$RUN.tsv" --code "$CODE"
