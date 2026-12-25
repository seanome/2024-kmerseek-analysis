#!/bin/bash
# Build the small conda environment that counts residues for Figure 1b: seqkit (the
# counter) and pigz (gzip integrity test). GNU datamash is installed too, but no script
# uses it.
# It goes in $GROUP_HOME, next to the group's other environments, as Sherlock asks.
#SBATCH --job-name=fig1b-env
#SBATCH --partition=hns,normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=%x.%j.out
set -euo pipefail

ENV="$GROUP_HOME/olgabot/envs/fig1b-seqkit"
MM="$GROUP_HOME/olgabot/envs/bin/micromamba-2.3.3-0"
export MAMBA_ROOT_PREFIX="$SCRATCH/.micromamba-root"

if [ ! -x "$ENV/bin/seqkit" ]; then
  "$MM" create -y -p "$ENV" -c conda-forge -c bioconda \
    seqkit pigz datamash
fi
"$ENV/bin/seqkit" version
"$ENV/bin/pigz" --version
"$ENV/bin/datamash" --version | head -1
"$MM" list -p "$ENV" > "$ENV.conda-list.txt"
"$MM" env export -p "$ENV" --explicit > "$ENV.lock.txt"
echo "wrote $ENV.lock.txt"
