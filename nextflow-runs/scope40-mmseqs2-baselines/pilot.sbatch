#!/usr/bin/env bash
#SBATCH --job-name=mmseqs-nopf-pilot
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --partition=normal,hns
#SBATCH --output=%x.%j.log
# Pilot: 200 benchmark queries against all 15,177 domains, every setting, to size the full run.
set -euo pipefail
W=$SCRATCH/scope/results-scope40-mmseqs2-baselines
T=$SCRATCH/scope/results-scope40-hitlists/db_cache/mmseqs_db/real_mmdb/db
img=$SCRATCH/apptainer-cache/quay.io-biocontainers-mmseqs2@sha256-3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef.img
mkdir -p $W/pilot
cd $W/pilot
apptainer exec -B $SCRATCH $img mmseqs createsubdb pilot_ids.txt $T qdb --id-mode 1 > /dev/null
for s in foldseek_published no_prefilter exhaustive_search; do
  $W/run_mmseqs.sh $s $W/pilot/qdb $T $W/pilot
done
