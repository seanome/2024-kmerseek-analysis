#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a Slurm allocation}" "${SCRATCH:?}"
code=${1:?committed clade-exclusion source}
workflow=${2:?pinned legacy workflow directory}
root=${3:?launch root}
module load devel python/3.12.1 biology nextflow/25.04.7
python3 "$code/swissprot_preflight.py" --code "$code" --root "$root" \
  --qfo "$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo" \
  --trace-root "$SCRATCH/2024-kmerseek-invertebrate-dark-set/nextflow-runs/invertebrate-dark-set" \
  --trace-root "$SCRATCH/2024-kmerseek-invertebrate-dark-set-0.4/nextflow-runs/invertebrate-dark-set/runs"
export NXF_OPTS='-Xms512m -Xmx3g -XX:ActiveProcessorCount=2'
pids=()
for rank in order class subphylum; do
  (
    cd "$root/$rank"
    nextflow config "$workflow" -profile sherlock -c "$root/resources.config" > resolved.config
    nextflow run "$workflow/main.nf" -profile sherlock -c "$root/resources.config" -resume \
      --registry "$root/$rank/registry.json" --species "$(cat species.txt)" \
      --qfo_dir "$root" --swissprot_dat "$root/inputs/uniprot_sprot.dat.gz" \
      --reference_cache "$root/$rank/reference" --outdir "$root/$rank/results" \
      --run_tag "$rank" --with_kmerseek false --with_disorder false \
      --with_length_comparison false --max_forks 50 --queue_size 50 \
      --submit_rate_limit '5/1min'
  ) > "$root/$rank.driver.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
