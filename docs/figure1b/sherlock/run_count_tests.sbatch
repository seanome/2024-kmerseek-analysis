#!/bin/bash
# Run the seqkit tests of tests/test_figure1b_entropy.py on Sherlock, with the same
# seqkit, pigz and GNU sort that count the real databases.
#
#   sbatch run_count_tests.sbatch <copy of the repo with tests/ and docs/figure1b/>
#SBATCH --job-name=fig1b-tests
#SBATCH --partition=hns,normal
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=%x.%j.out
set -euo pipefail
REPO="${1:?repo copy}"
ENV="$GROUP_HOME/olgabot/envs/fig1b-seqkit"
MM="$GROUP_HOME/olgabot/envs/bin/micromamba-2.3.3-0"
export MAMBA_ROOT_PREFIX="$SCRATCH/.micromamba-root"
if [ ! -x "$ENV/bin/pytest" ]; then
  "$MM" install -y -p "$ENV" -c conda-forge python=3.12 pytest
  "$MM" env export -p "$ENV" --explicit > "$ENV.lock.txt"
fi
export PATH="$ENV/bin:$PATH"
cd "$REPO"
python -m pytest -v -p no:cacheprovider tests/test_figure1b_entropy.py \
  -k "multiline or truncated or missing_input or wrong_headers"
