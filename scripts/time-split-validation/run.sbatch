#!/bin/bash
#SBATCH --job-name=timesplit-fix-validation
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
repo=${1:?source checkout}
out=${2:?new validation directory}
module load biology nextflow/25.04.7 system git
nf=/share/software/user/open/nextflow/25.04.7/bin/nextflow
bin="$repo/nextflow-runs/time-split-pfam/bin"
image="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2.img"
mkdir -p "$out"
export TMPDIR="$L_SCRATCH_JOB"
export NXF_OPTS='-Xms512m -Xmx2g -XX:ActiveProcessorCount=1'
export POLARS_MAX_THREADS=1
export APPTAINERENV_POLARS_MAX_THREADS=1
cd "$out"
git -C "$repo" rev-parse HEAD > source-commit.txt
"$nf" config -profile sherlock "$repo/nextflow-runs/time-split-pfam" > resolved-sherlock.config
apptainer exec --bind "$SCRATCH" "$image" python3 "$bin/test_score_transfers.py" > scorer-fixture.log 2>&1
apptainer exec --bind "$SCRATCH" "$image" python3 "$repo/scripts/time-split-validation/zero_hits.py" "$repo" > zero-hit.json
make -C "$repo/nextflow-runs/time-split-pfam" stub STUB_DIR="$out/stub" NEXTFLOW="$nf" > stub.log 2>&1
apptainer exec --bind "$SCRATCH" "$image" python3 "$repo/scripts/time-split-validation/check.py" prepare --run "$SCRATCH/280-time-split" --out "$out" > coverage.json
"$nf" run "$repo/scripts/time-split-validation/score.nf" \
  --pilot_results "$SCRATCH/280-time-split/results-pilot-kmerseek0.6" \
  --inputs "$SCRATCH/280-time-split/inputs/pilot" \
  --reference_dir "$SCRATCH/280-time-split/inputs/reference" \
  --score_batch_rows 500000 --validation_settings "$out/settings.tsv" --outdir "$out/results" --query_chunk_size 2000
apptainer exec --bind "$SCRATCH" "$image" python3 "$repo/scripts/time-split-validation/check.py" check --run "$SCRATCH/280-time-split" --out "$out" > comparison.json
apptainer exec --bind "$SCRATCH" "$image" python3 "$bin/leaderboard_rows.py" \
  --scores "$out/results/scores" --inputs "$SCRATCH/280-time-split/inputs/pilot" \
  --settings "$out/settings.tsv" --kmerseek-version 0.6.0-rc1 --reference-tag sprot2019_08 \
  --pr-same-from region-length-scaled --commit "$(cat source-commit.txt)" --half tune --out "$out/leaderboard" > exporter.log
printf 'PASS\n' > validation.status
