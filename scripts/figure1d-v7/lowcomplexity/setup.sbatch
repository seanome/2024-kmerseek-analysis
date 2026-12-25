#!/bin/bash
# Figure 1d low-complexity work, one-time setup on Sherlock:
#   1. the Python environment for the label and table scripts, in $GROUP_HOME;
#   2. the kmerseek 0.6.0 release image, pinned by digest, in $SCRATCH/apptainer-cache
#      under the name Nextflow gives a digest-pinned image, so the main calibration
#      searches find it too. Skipped when the file is already there.
# Submit from the clone, after making the log folder (Slurm does not make it):
#   mkdir -p /scratch/users/olgabot/fig1d-v7-lowcomplexity/logs
#   sbatch scripts/figure1d-v7/lowcomplexity/setup.sbatch
#SBATCH --job-name=fig1d-lc-setup
#SBATCH --partition=hns,normal
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/users/olgabot/fig1d-v7-lowcomplexity/logs/%x.%j.out
set -euo pipefail

repo=$SLURM_SUBMIT_DIR  # submit from the clone's top folder
envs=$GROUP_HOME/olgabot/envs
env=$envs/fig1d-lowcomplexity
mm=$envs/bin/micromamba-2.3.3-0
export MAMBA_ROOT_PREFIX=$envs/.micromamba-root

if [ ! -x "$env/bin/python" ]; then
  "$mm" create -y -p "$env" -f "$repo/scripts/figure1d-v7/lowcomplexity/environment.yml"
fi
"$mm" env export -p "$env" --explicit --md5 > "$envs/fig1d-lowcomplexity.lock.txt" \
  || "$mm" list -p "$env" > "$envs/fig1d-lowcomplexity.lock.txt"
"$env/bin/python" -c 'import polars, pyarrow; print("polars", polars.__version__)'
"$env/bin/seqkit" version

digest=9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6
cache=$SCRATCH/apptainer-cache
img=$cache/docker.io-olgabot-kmerseek@sha256-$digest.img
export APPTAINER_CACHEDIR=$cache/cache
if [ -s "$img" ]; then
  echo "image already present: $img"
else
  tmp=$cache/.fig1d-lc-pull.$SLURM_JOB_ID.img
  apptainer pull "$tmp" "docker://docker.io/olgabot/kmerseek@sha256:$digest"
  # Another job may have pulled the same image meanwhile; keep the first one.
  if [ -s "$img" ]; then command rm -f "$tmp"; else mv -n "$tmp" "$img"; fi
fi
apptainer exec "$img" kmerseek --version
apptainer exec "$img" cat /etc/kmerseek_git_sha 2>/dev/null || true
apptainer exec "$img" kmerseek search --help | grep -E -- '--max-evalue|--max-query-pvalue|--pr-same-from' || true
sha256sum "$img"
