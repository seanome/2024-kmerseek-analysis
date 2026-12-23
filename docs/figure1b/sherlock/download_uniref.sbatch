#!/bin/bash
# Download one UniRef representative FASTA from UniProt's current release, then check it.
#
#   sbatch download_uniref.sbatch uniref50     (or uniref90, uniref100)
#
# Writes to $SCRATCH/uniprot/<release>/uniref/<level>/:
#   <level>.fasta.gz, RELEASE.metalink, <level>.release_note, relnotes.txt,
#   download_record.tsv (url, bytes, Last-Modified, md5 expected/observed, dates).
# Stops with an error if the metalink's release is not the one this run expects, if the
# byte count or the md5 differs from the metalink, or if the release changes mid-download.
#SBATCH --job-name=fig1b-dl
#SBATCH --partition=hns,normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=%x.%j.out
set -euo pipefail

LEVEL="${1:?usage: download_uniref.sbatch uniref100|uniref90|uniref50}"
RELEASE="${RELEASE:-2026_04}"
BASE="https://ftp.uniprot.org/pub/databases/uniprot/current_release"
URL="$BASE/uniref/$LEVEL/$LEVEL.fasta.gz"
OUT="$SCRATCH/uniprot/$RELEASE/uniref/$LEVEL"
mkdir -p "$OUT"
cd "$OUT"

echo "host $(hostname) job ${SLURM_JOB_ID:-none} start $(date -u +%FT%TZ)"
curl -fsS --retry 5 -o RELEASE.metalink "$BASE/uniref/$LEVEL/RELEASE.metalink"
curl -fsS --retry 5 -o "$LEVEL.release_note" "$BASE/uniref/$LEVEL/$LEVEL.release_note"
curl -fsS --retry 5 -o relnotes.txt "$BASE/relnotes.txt"

version=$(grep -o '<version>[^<]*' RELEASE.metalink | head -1 | sed 's/<version>//')
[ "$version" = "$RELEASE" ] || { echo "metalink says $version, expected $RELEASE" >&2; exit 2; }
# The <file> block for this FASTA holds its size and md5.
block=$(awk -v f="$LEVEL.fasta.gz" '$0 ~ "name=\""f"\"" {p=1} p {print} p && /<\/file>/ {exit}' RELEASE.metalink)
size=$(echo "$block" | grep -o '<size>[0-9]*' | sed 's/<size>//' || true)
md5_expected=$(echo "$block" | grep -o '<hash type="md5">[0-9a-f]*' | sed 's/.*>//' || true)
[ -n "$size" ] && [ -n "$md5_expected" ] || { echo "no size/md5 in metalink" >&2; exit 2; }
last_modified=$(curl -fsSI "$URL" | tr -d '\r' | awk -F': ' 'tolower($1)=="last-modified"{print $2}')
echo "release $version size $size md5 $md5_expected last-modified $last_modified"

# Resumable: -C - continues a partial file from an earlier attempt. Sherlock's curl is
# too old for --retry-all-errors, so a dropped connection is retried by this loop.
start=$(date +%s)
for attempt in $(seq 1 20); do
  if curl -fsS --retry 5 --retry-delay 30 -C - -o "$LEVEL.fasta.gz" "$URL"; then break; fi
  [ "$(stat -c %s "$LEVEL.fasta.gz" 2>/dev/null || echo 0)" = "$size" ] && break
  echo "attempt $attempt stopped at $(stat -c %s "$LEVEL.fasta.gz" 2>/dev/null || echo 0) bytes; retrying" >&2
  [ "$attempt" = 20 ] && { echo "gave up after 20 attempts" >&2; exit 6; }
  sleep 60
done
seconds=$(( $(date +%s) - start ))

# The release must not have changed while the file was coming down.
curl -fsS --retry 5 -o RELEASE.metalink.after "$BASE/uniref/$LEVEL/RELEASE.metalink"
cmp -s RELEASE.metalink RELEASE.metalink.after || { echo "metalink changed during download; removed the file" >&2; rm -f "$LEVEL.fasta.gz"; exit 3; }
rm -f RELEASE.metalink.after

bytes=$(stat -c %s "$LEVEL.fasta.gz")
[ "$bytes" = "$size" ] || { echo "size $bytes != metalink $size; removed the file" >&2; rm -f "$LEVEL.fasta.gz"; exit 4; }
md5_observed=$(md5sum "$LEVEL.fasta.gz" | cut -d' ' -f1)
[ "$md5_observed" = "$md5_expected" ] || { echo "md5 $md5_observed != metalink $md5_expected; removed the file" >&2; rm -f "$LEVEL.fasta.gz"; exit 5; }

{
  printf 'file\turl\trelease\tbytes\tlast_modified\tmd5_metalink\tmd5_observed\tdownload_seconds\tdate_downloaded\n'
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$LEVEL.fasta.gz" "$URL" "$version" "$bytes" \
    "$last_modified" "$md5_expected" "$md5_observed" "$seconds" "$(date -u +%FT%TZ)"
} > download_record.tsv
cat download_record.tsv
echo "done $(date -u +%FT%TZ)"
