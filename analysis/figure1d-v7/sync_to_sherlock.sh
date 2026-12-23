#!/bin/bash
# Copy this folder's code and the fixed settings manifest to Sherlock (run on the laptop).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs   # the jobs write their logs here, and Slurm does not make the folder
DEST=sherlock:/scratch/users/olgabot/fig1d-v7-code/
rsync -a --exclude results --exclude figure --exclude __pycache__ ./ "$DEST"
rsync -a ../../docs/figure1d-v7/settings_manifest.json "$DEST"
