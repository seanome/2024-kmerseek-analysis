#!/usr/bin/env bash
#SBATCH --job-name=mmseqs-scope40-baselines
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=normal,hns
#SBATCH --output=%x.%j.log
# The 5,713 benchmark queries (NAME column of data/tea_scope40_rocx_files/foldseek.rocx) against
# all 15,177 SCOPe40 domains, in every MMseqs2 setting. A query's hits do not depend on the other
# queries, so searching only the scored queries gives the same per-query results as all-vs-all;
# except, possibly, for exhaustive_search, where MMseqs2 swaps query and target (not checked).
# Sizing, from the pilot (200 queries, 16 cores, 2026-12-19): --prefilter-mode 2 took 3.3 s and
# 120 MB, and wrote 6,900 hits per query; the other settings took under 10 s and 0.9 GB. The full
# run is 29x the pilot: a few minutes, about 40 M rows for no_prefilter.
set -euo pipefail
W=$SCRATCH/scope/results-scope40-mmseqs2-baselines
T=$SCRATCH/scope/results-scope40-hitlists/db_cache/mmseqs_db/real_mmdb/db
img=$SCRATCH/apptainer-cache/quay.io-biocontainers-mmseqs2@sha256-3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef.img
mkdir -p $W/full
cd $W/full
apptainer exec -B $SCRATCH $img mmseqs createsubdb benchmark_query_ids.txt $T qdb --id-mode 1 > /dev/null
for s in aws_easy_search foldseek_published exhaustive_search no_prefilter; do
  $W/run_mmseqs.sh $s $W/full/qdb $T $W/full
done
