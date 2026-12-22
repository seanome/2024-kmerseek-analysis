#!/bin/bash
# Download one UniRef FASTA (release 2026_04) into $SCRATCH, check it, and decompress it
# once, because needletail reads a .gz file on one thread only.
#
#   sbatch fetch_uniref.sbatch uniref50     (or uniref90, uniref100)
#
# Writes $SCRATCH/uniprot/2026_04/uniref/<level>/{<level>.fasta.gz, <level>.fasta,
# RELEASE.metalink, download_record.tsv}. Never reads or writes $GROUP_SCRATCH.
# A .gz already here with the md5 PR 257 recorded for the same file on 2026-12-19 is used as
# it is. Otherwise the job continues or starts the download. It stops if UniProt's current
# release is no longer 2026_04, or if the finished file has another md5; that file is deleted,
# so that the next submission starts clean.
# Partition, time and memory are set by scripts/kmer_occupancy_sherlock.py.
set -euo pipefail

LEVEL="${1:?usage: fetch_uniref.sbatch uniref50|uniref90|uniref100}"
RELEASE=2026_04
case "$LEVEL" in
  uniref50)  MD5=0dd988dc772143255691f30c0fb9e396 ;;
  uniref90)  MD5=9410e1bb6269000a1b1c332854c75322 ;;
  uniref100) MD5=923e539321e9bfe6a9b74d343284d600 ;;
  *) echo "unknown level $LEVEL" >&2; exit 2 ;;
esac
BASE="https://ftp.uniprot.org/pub/databases/uniprot/current_release/uniref/$LEVEL"
OUT="$SCRATCH/uniprot/$RELEASE/uniref/$LEVEL"
mkdir -p "$OUT"
cd "$OUT"
echo "host $(hostname) job ${SLURM_JOB_ID:-none} start $(date -u +%FT%TZ)"

if [ -s "$LEVEL.fasta" ] && [ -s download_record.tsv ]; then
  echo "$OUT/$LEVEL.fasta already made; nothing to do"
  exit 0
fi

gz_md5() { md5sum "$LEVEL.fasta.gz" | cut -d' ' -f1; }
gz_bytes() { stat -c %s "$LEVEL.fasta.gz" 2>/dev/null || echo 0; }
# Give up on a transfer slower than 100 kB/s for a minute, so a stalled one is retried.
FLOOR="--speed-limit 100000 --speed-time 60"

md5=none
if [ -s "$LEVEL.fasta.gz" ]; then md5=$(gz_md5); fi
if [ "$md5" = "$MD5" ]; then
  echo "$LEVEL.fasta.gz is already here with the right md5; not downloading"
else
  curl -fsSL $FLOOR --retry 5 -o RELEASE.metalink "$BASE/RELEASE.metalink"
  version=$(grep -o '<version>[^<]*' RELEASE.metalink | head -1 | sed 's/<version>//' || true)
  [ "$version" = "$RELEASE" ] || { echo "UniProt now serves ${version:-a page with no version tag}, not $RELEASE: stop and ask" >&2; exit 3; }
  size=$(curl -fsSIL $FLOOR --retry 5 "$BASE/$LEVEL.fasta.gz" | tr -d '\r' \
    | awk 'tolower($1) == "content-length:" {n = $2} END {print n}')
  [ -n "$size" ] || { echo "the server gave no size for $LEVEL.fasta.gz" >&2; exit 4; }

  # Resumable download. No --retry here: after a stalled transfer curl's own retry cuts the
  # file back to where that call began, while this loop continues from the last byte.
  # Asking for bytes past the end is an error, so stop as soon as the size is right.
  for attempt in $(seq 1 20); do
    [ "$(gz_bytes)" -ge "$size" ] && break
    if curl -fsSL $FLOOR -C - -o "$LEVEL.fasta.gz" "$BASE/$LEVEL.fasta.gz"; then break; fi
    echo "attempt $attempt stopped at $(gz_bytes) of $size bytes" >&2
    [ "$attempt" = 20 ] && { echo "gave up after 20 attempts; submit again to continue" >&2; exit 4; }
    sleep 60
  done
  md5=$(gz_md5)
  if [ "$md5" != "$MD5" ]; then
    echo "md5 $md5 != expected $MD5; deleting the file, submit again to download it anew" >&2
    rm -f "$LEVEL.fasta.gz"
    exit 5
  fi
fi

pigz -dc -p "${SLURM_CPUS_PER_TASK:-4}" "$LEVEL.fasta.gz" > "$LEVEL.fasta.partial"
mv "$LEVEL.fasta.partial" "$LEVEL.fasta"

printf 'file\trelease\tmd5\tgz_bytes\tfasta_bytes\tdate\n%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$LEVEL.fasta.gz" "$RELEASE" "$md5" "$(gz_bytes)" \
  "$(stat -c %s "$LEVEL.fasta")" "$(date -u +%FT%TZ)" > download_record.tsv
cat download_record.tsv
echo "done $(date -u +%FT%TZ)"
