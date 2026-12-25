#!/bin/bash
# Pull the kmerseek 0.6.0 release image by digest into the shared Apptainer cache and record
# its identity, version and search help. Run from analysis/figure1d-v7 on Sherlock:
#   sbatch jobs/pull_image.sbatch
#SBATCH --job-name=fig1d-pull
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
DIGEST=sha256:9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6
IMG="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-${DIGEST#sha256:}.img"
OUT="$SCRATCH/scope/results-scope40-v060-release-fig1d/provenance"
mkdir -p "$OUT"
export APPTAINER_CACHEDIR="$L_SCRATCH_JOB/apptainer-cache" APPTAINER_TMPDIR="$L_SCRATCH_JOB/tmp"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
if [ ! -s "$IMG" ]; then
    apptainer pull "$IMG.part" "docker://olgabot/kmerseek@${DIGEST}"
    mv "$IMG.part" "$IMG"
fi
{
    echo "image_ref	docker://olgabot/kmerseek@${DIGEST}"
    echo "image_file	$IMG"
    echo "image_file_sha256	$(sha256sum "$IMG" | cut -d' ' -f1)"
    echo "pulled_on	$(date -Is)"
} > "$OUT/release_image.tsv"
apptainer inspect "$IMG" > "$OUT/release_image.inspect.txt"
apptainer exec "$IMG" kmerseek --version > "$OUT/release_kmerseek_version.txt" 2>&1
apptainer exec "$IMG" kmerseek search --help > "$OUT/release_search_help.txt" 2>&1
apptainer exec "$IMG" sh -c 'command -v python3 && python3 -c "import polars; print(polars.__version__)"' \
    > "$OUT/release_python.txt" 2>&1 || echo "no python3/polars in the release image" >> "$OUT/release_python.txt"
RC1="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
apptainer exec "$RC1" kmerseek search --help > "$OUT/rc1_search_help.txt" 2>&1
cat "$OUT"/release_image.tsv "$OUT"/release_kmerseek_version.txt "$OUT"/release_python.txt
