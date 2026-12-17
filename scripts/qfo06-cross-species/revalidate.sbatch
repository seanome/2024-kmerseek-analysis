#!/bin/bash
#SBATCH --job-name=qfo-cross-revalidate
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail
repo=${1:?Repository required}
out=${2:?Existing pilot directory required}
command rm -f "$out/validation.status"
printf '%s\n' "$SLURM_JOB_ID" > "$out/revalidation-attempt.txt"
export TMPDIR="${L_SCRATCH_JOB:?}"
export POLARS_MAX_THREADS=2
for pair in mouse:ecoli ecoli:mouse mouse:human; do
    query=${pair%:*}
    target=${pair#*:}
    apptainer exec --bind "$SCRATCH:$SCRATCH" \
      "$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2.img" \
      python3 "$repo/scripts/qfo06-cross-species/check_pair.py" "$out/${query}_vs_${target}" "$query" "$target"
done
printf 'PASS\n' > "$out/validation.status"
