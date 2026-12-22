#!/bin/bash
set -euo pipefail
: "${SCRATCH:?Run on Sherlock}"
repo=$(cd "$(dirname "$0")/../.." && pwd)
root="$SCRATCH/cys-rc1-20261216"
history="$SCRATCH/2024-kmerseek-analysis-cys-frameworks/nextflow-runs/cys-frameworks"
image="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
test -s "$image"
mkdir -p "$root"
for mode in cys2-pilot cys2; do
 python3 "$repo/scripts/prepare_cys_v060.py" --history "$history" --mode "$mode" --out "$root/$mode" --data "$SCRATCH/data/cys-frameworks"
done
pilot=$(sbatch --parsable -p hns,normal --time=2-00:00:00 --cpus-per-task=2 --mem=8G --job-name=cys-rc1-pilot --output="$root/cys2-pilot/head.%j.log" "$repo/scripts/cys-rc1/head.sh" "$repo" "$root/cys2-pilot" cys2-pilot)
printf '%s\n' "$pilot" > "$root/cys2-pilot/jobid"
full=$(sbatch --parsable -p hns,normal --time=2-00:00:00 --cpus-per-task=2 --mem=8G --dependency="afterok:$pilot" --kill-on-invalid-dep=yes --job-name=cys-rc1-full --output="$root/cys2/head.%j.log" "$repo/scripts/cys-rc1/head.sh" "$repo" "$root/cys2" cys2)
printf '%s\n' "$full" > "$root/cys2/jobid"
printf 'Pilot %s; full rerun %s (after successful pilot)\n' "$pilot" "$full"
