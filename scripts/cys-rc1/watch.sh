#!/bin/bash
set -euo pipefail
case "${1:-cys2-pilot}" in cys2|cys2-pilot) mode=${1:-cys2-pilot};; *) exit 2;; esac
job=$(cat "${SCRATCH:?}/cys-rc1-20261216/$mode/jobid")
row=$(squeue -h -j "$job" -o '%T %N')
state=${row%% *}; node=${row#* }
if [ "$state" != RUNNING ]; then
 echo "$mode: ${state:-not in queue} (job $job)"
 exit 0
fi
exec ssh -t "$node" tmux -S "/tmp/cys-rc1-$job" attach-session -r -t nextflow
