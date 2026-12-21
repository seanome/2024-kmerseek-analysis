#!/bin/bash
# Download one UniRef FASTA (release 2026_04) into $SCRATCH, check it, and decompress it
# once, because needletail reads a .gz file on one thread only.
#
#   sbatch fetch_uniref.sbatch uniref50     (or uniref90, uniref100)
#
# Writes $SCRATCH/uniprot/2026_04/uniref/<level>/{<level>.fasta.gz, <level>.fasta,
# RELEASE.metalink, download_record.tsv}. Never reads or writes $GROUP_SCRATCH.
# Stops if UniProt's current release is no longer 2026_04, or if the md5 differs from the
# one PR 257 recorded for the same file on 2026-12-19.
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

curl -fsS --retry 5 -o RELEASE.metalink "$BASE/RELEASE.metalink"
version=$(grep -o '<version>[^<]*' RELEASE.metalink | head -1 | sed 's/<version>//')
[ "$version" = "$RELEASE" ] || { echo "UniProt now serves $version, not $RELEASE: stop and ask" >&2; exit 3; }

# Resumable download; Sherlock's curl has no --retry-all-errors, so loop.
for attempt in $(seq 1 20); do
  if curl -fsS --retry 5 --retry-delay 30 -C - -o "$LEVEL.fasta.gz" "$BASE/$LEVEL.fasta.gz"; then break; fi
  echo "attempt $attempt stopped at $(stat -c %s "$LEVEL.fasta.gz" 2>/dev/null || echo 0) bytes" >&2
  [ "$attempt" = 20 ] && { echo "gave up after 20 attempts" >&2; exit 4; }
  sleep 60
done
md5=$(md5sum "$LEVEL.fasta.gz" | cut -d' ' -f1)
[ "$md5" = "$MD5" ] || { echo "md5 $md5 != expected $MD5" >&2; exit 5; }

pigz -dc -p "${SLURM_CPUS_PER_TASK:-4}" "$LEVEL.fasta.gz" > "$LEVEL.fasta.partial"
mv "$LEVEL.fasta.partial" "$LEVEL.fasta"

printf 'file\trelease\tmd5\tgz_bytes\tfasta_bytes\tdate\n%s\t%s\t%s\t%s\t%s\t%s\n' \
  "$LEVEL.fasta.gz" "$version" "$md5" "$(stat -c %s "$LEVEL.fasta.gz")" \
  "$(stat -c %s "$LEVEL.fasta")" "$(date -u +%FT%TZ)" > download_record.tsv
cat download_record.tsv
echo "done $(date -u +%FT%TZ)"
