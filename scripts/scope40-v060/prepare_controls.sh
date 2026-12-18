#!/bin/bash
# Print the existing PR 238 control target with the figure's exact 16 searches.
# This script never submits a job. The output is a plan for review.
set -euo pipefail
: "${SCRATCH:?Run this planning script on Sherlock, where SCRATCH is set}"
FIGURE_REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PIPELINE_REPO="${1:?Pass the PR 238 checkout path}"
PIPELINE="$PIPELINE_REPO/nextflow-runs/scope40-alphabet-ksize-v040"
SEARCHES="$FIGURE_REPO/docs/scope40-v060/shuffled_searches.txt"
test "$(wc -l < "$SEARCHES" | tr -d ' ')" = 16
make -n -C "$PIPELINE" run-v060-controls-shuffled-sbatch \
  V050_CTRL_LIST="$SEARCHES" PROFILE=sherlock HEAD_ACCOUNT= \
  SHUFFLE_K=2 SHUFFLE_SEED=1 \
  TRACE_RUNS="$PIPELINE/runs" \
  V060_CTRL_SHUF_VARS="OUTDIR=${SCRATCH}/scope/results-scope40-alphabet-ksize-v060-figure-shuffled-k2-seed1 LAUNCH_DIR=$PIPELINE/runs/v060-figure-controls-shuffled HEAD_JOBNAME=nfdrv-scope40-v060-figshuf HEAD_SESSION=scope40v060figshuf"
