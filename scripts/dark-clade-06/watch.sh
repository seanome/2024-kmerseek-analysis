#!/bin/bash
set -euo pipefail
: "${SCRATCH:?Run on Sherlock}"
job=$(cat "$SCRATCH/dark-clade-06-20261216/pilot.jobid")
row=$(squeue -h -j "$job" -o '%T %N' || true)
state=${row%% *};node=${row#* }
if [ "$state" != RUNNING ]; then
    echo "Dark-clade pilot: ${state:-not in queue} (job $job). Run make watch again after it starts."
    exit 0
fi
exec ssh -t "$node" tmux -S "/tmp/dark-clade06-$job" attach-session -r -t nextflow
