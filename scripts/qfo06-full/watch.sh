#!/bin/bash
set -euo pipefail
: "${SCRATCH:?Run on Sherlock}"
species=${1:-ecoli}
case "$species" in mouse|chicken|zebrafish|ciona|fly|worm|yeast|arabidopsis|ecoli) ;; *) echo 'Unknown target species'; exit 2;; esac
file="$SCRATCH/qfo06-full-proteome-20261216/$species.jobid"
[ -f "$file" ] || { echo "No job recorded for $species"; exit 1; }
job=$(cat "$file")
row=$(squeue -h -j "$job" -o '%T %N' || true)
state=${row%% *};node=${row#* }
if [ "$state" != RUNNING ]; then
    echo "$species: ${state:-not in queue} (job $job). Run make watch SPECIES=$species again after it starts."
    exit 0
fi
# Array task IDs and SlurmJobID differ; read the actual job's socket identifier.
numeric=$(scontrol show job "$job" -o | sed -n 's/^JobId=\([0-9]*\).*/\1/p')
exec ssh -t "$node" tmux -S "/tmp/qfo06-$numeric" attach-session -r -t nextflow
