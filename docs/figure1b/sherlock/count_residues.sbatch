#!/bin/bash
# Count every letter in one protein FASTA with seqkit, for Figure 1b.
#
#   sbatch count_residues.sbatch <name> <fasta.gz> <header regex> <out dir>
#
# seqkit fx2tab prints, for each record, its length and its count of each letter we ask
# for (case ignored: seqkit's -C ignores case). awk only adds the columns up. Everything
# is pooled across records: no weighting, no per-protein averaging, no masking.
#
# Writes to <out dir>/<name>/:
#   letter_counts.tsv   symbol, count. The 20 standard letters and X B Z J U O (seqkit
#                       -C), then "other" = total length minus those 26 letters, and
#                       "total_length". '*' and '-' are not in LETTERS: the unquoted loop
#                       below would turn '*' into the names of the files in the folder.
#                       They are left to "other".
#   other_symbols.tsv   what "other" is made of: every symbol that is not a letter A-Z,
#                       counted by seqkit seq -s | tr -d 'A-Za-z' | fold -w1 | sort | uniq -c,
#                       plus letters outside the 26 (none in UniProt; checked by the sum).
#   record_checks.tsv   records, empty records, headers not matching <header regex>,
#                       duplicate IDs.
#   seqkit_stats.tsv    seqkit stats -a -T on the whole file.
#   gzip_test.txt       pigz -t result (the whole file decompresses cleanly).
#   subset_check.tsv    the first 20,000 records counted a second way
#                       (seqkit seq -s | fold -w1 | sort | uniq -c) next to fx2tab's count.
#   versions.txt, input_sha256.txt
# The job fails, and leaves no letter_counts.tsv, if any step fails.
#SBATCH --job-name=fig1b-count
#SBATCH --partition=hns,normal
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x.%j.out
set -euo pipefail

NAME="${1:?name}"
FASTA="${2:?fasta}"
HEADER_REGEX="${3:?header regex}"
OUTROOT="${4:?out dir}"
ENV="$GROUP_HOME/olgabot/envs/fig1b-seqkit"
export PATH="$ENV/bin:$PATH"
export LC_ALL=C
OUT="$OUTROOT/$NAME"
TMP="${L_SCRATCH_JOB:-$(mktemp -d)}/$NAME"
mkdir -p "$OUT" "$TMP"
command rm -f "$OUT/letter_counts.tsv"
THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "host $(hostname) job ${SLURM_JOB_ID:-none} start $(date -u +%FT%TZ)"
{ seqkit version; pigz --version 2>&1; awk --version | head -1; sort --version | head -1; } > "$OUT/versions.txt"
[ -s "$FASTA" ] || { echo "missing or empty input $FASTA" >&2; exit 2; }

LETTERS="A C D E F G H I K L M N P Q R S T V W Y X B Z J U O"
CFLAGS=()
for l in $LETTERS; do CFLAGS+=(-C "$l"); done

# Whole-file gzip test and sha256 run beside the count; each reads the file once.
( pigz -t "$FASTA" && echo ok > "$TMP/gzip_test.txt" || echo FAILED > "$TMP/gzip_test.txt" ) &
pid_gz=$!
( sha256sum "$FASTA" > "$TMP/input_sha256.txt" ) &
pid_sha=$!
# Symbols that are not letters (stops, gaps, anything else), by a second full read.
( seqkit seq -t protein -s -w 0 "$FASTA" | tr -d 'A-Za-z\n' | fold -w1 | sort | uniq -c \
    | awk '{print $2"\t"$1}' > "$TMP/other_symbols.tsv" ) &
pid_other=$!

# -n: no sequence column; full header in column 1 (checked against the regex), then
# length, then one count column per letter in LETTERS order. IDs go to a file for the
# duplicate check.
seqkit fx2tab -j "$THREADS" -t protein -n -l "${CFLAGS[@]}" "$FASTA" \
| awk -F'\t' -v regex="$HEADER_REGEX" -v letters="$LETTERS" -v ids="$TMP/ids.txt" '
  BEGIN { n = split(letters, L, " ") }
  {
    records++
    if ($1 !~ regex) { bad++; if (bad <= 5) print "header not matching: " $1 > "/dev/stderr" }
    split($1, w, " "); print w[1] > ids
    if ($2 == 0) empty++
    total += $2
    for (i = 1; i <= n; i++) c[i] += $(i + 2)
  }
  END {
    listed = 0
    for (i = 1; i <= n; i++) { printf "%s\t%.0f\n", L[i], c[i] > "'"$TMP"'/letters.tsv"; listed += c[i] }
    printf "other\t%.0f\n", total - listed > "'"$TMP"'/letters.tsv"
    printf "total_length\t%.0f\n", total > "'"$TMP"'/letters.tsv"
    printf "records\t%.0f\nempty_records\t%.0f\nheaders_not_matching\t%.0f\n", records, empty, bad > "'"$TMP"'/checks.tsv"
  }'
dups=$(sort -S 8G --parallel="$THREADS" -T "$TMP" "$TMP/ids.txt" | uniq -d | wc -l | tr -d ' ')
printf 'duplicate_ids\t%s\n' "$dups" >> "$TMP/checks.tsv"
command rm -f "$TMP/ids.txt"

seqkit stats -j "$THREADS" -a -T -t protein "$FASTA" > "$TMP/seqkit_stats.tsv"
# One wait per job: `wait a b c` returns only the last job's status.
wait "$pid_gz"
wait "$pid_sha" || { echo "sha256sum failed" >&2; exit 3; }
wait "$pid_other" || { echo "non-letter symbol count failed" >&2; exit 3; }
[ -s "$TMP/input_sha256.txt" ] || { echo "empty sha256" >&2; exit 3; }
grep -qx ok "$TMP/gzip_test.txt" || { echo "gzip test failed" >&2; exit 3; }

# Second count of a deterministic subset, by a different route.
seqkit head -n 20000 "$FASTA" > "$TMP/subset.fa"
seqkit seq -s -w 0 "$TMP/subset.fa" | fold -w1 | tr 'a-z' 'A-Z' | sort | uniq -c \
  | awk '{print $2"\t"$1}' | sort > "$TMP/subset_fold.tsv"
seqkit fx2tab -t protein -n "${CFLAGS[@]}" "$TMP/subset.fa" \
  | awk -F'\t' -v letters="$LETTERS" 'BEGIN{n=split(letters,L," ")} {for(i=1;i<=n;i++) c[i]+=$(i+1)}
      END{for(i=1;i<=n;i++) if (c[i] > 0) printf "%s\t%.0f\n", L[i], c[i]}' | sort > "$TMP/subset_fx2tab.tsv"
# Symbols fx2tab was not asked for are compared as one "other" row (length minus listed).
seqkit fx2tab -t protein -n -l "$TMP/subset.fa" | awk -F'\t' '{s+=$2} END{printf "%.0f\n", s}' > "$TMP/subset_len.txt"
listed=$(awk -F'\t' '{s+=$2} END{printf "%.0f", s}' "$TMP/subset_fx2tab.tsv")
printf 'other\t%.0f\n' "$(( $(cat "$TMP/subset_len.txt") - listed ))" >> "$TMP/subset_fx2tab.tsv"
awk -F'\t' -v letters="$LETTERS" 'BEGIN{n=split(letters,L," "); for(i=1;i<=n;i++) k[L[i]]=1}
    {if ($1 in k) print; else o+=$2} END{printf "other\t%.0f\n", o}' "$TMP/subset_fold.tsv" \
  | sort > "$TMP/subset_fold2.tsv"
sort -o "$TMP/subset_fx2tab.tsv" "$TMP/subset_fx2tab.tsv"
join -t $'\t' -a1 -a2 -e 0 -o 0,1.2,2.2 "$TMP/subset_fold2.tsv" "$TMP/subset_fx2tab.tsv" \
  | awk -F'\t' 'BEGIN{print "symbol\tfold_count\tfx2tab_count\tagree"} {print $0"\t"($2==$3?"yes":"no")}' \
  > "$TMP/subset_check.tsv"
if grep -q $'\tno$' "$TMP/subset_check.tsv"; then echo "subset counts disagree" >&2; cat "$TMP/subset_check.tsv" >&2; exit 4; fi

# Sanity: seqkit stats sum_len and num_seqs equal what awk added up.
stats_n=$(awk -F'\t' 'NR==2{print $4}' "$TMP/seqkit_stats.tsv")
stats_len=$(awk -F'\t' 'NR==2{print $5}' "$TMP/seqkit_stats.tsv")
awk_n=$(awk -F'\t' '$1=="records"{print $2}' "$TMP/checks.tsv")
awk_len=$(awk -F'\t' '$1=="total_length"{print $2}' "$TMP/letters.tsv")
[ "$stats_n" = "$awk_n" ] && [ "$stats_len" = "$awk_len" ] \
  || { echo "seqkit stats ($stats_n, $stats_len) != fx2tab sums ($awk_n, $awk_len)" >&2; exit 5; }

command cp "$TMP/checks.tsv" "$OUT/record_checks.tsv"
# Non-letter symbols plus letters outside the 26 must add up to "other".
other=$(awk -F'\t' '$1=="other"{print $2}' "$TMP/letters.tsv")
nonletter=$(awk -F'\t' '{s+=$2} END{printf "%.0f", s}' "$TMP/other_symbols.tsv")
echo "other $other, non-letter symbols $nonletter (difference = letters outside the 26)"
[ "$nonletter" -le "$other" ] || { echo "more non-letter symbols than other" >&2; exit 6; }
printf 'letters_outside_26\t%.0f\n' "$(( other - nonletter ))" >> "$TMP/other_symbols.tsv"
command cp "$TMP/seqkit_stats.tsv" "$TMP/gzip_test.txt" "$TMP/subset_check.tsv" "$TMP/input_sha256.txt" "$TMP/other_symbols.tsv" "$OUT/"
# Written last, so its presence means every check above passed.
command cp "$TMP/letters.tsv" "$OUT/letter_counts.tsv.part" && mv "$OUT/letter_counts.tsv.part" "$OUT/letter_counts.tsv"
cat "$OUT/record_checks.tsv" "$OUT/letter_counts.tsv"
echo "done $(date -u +%FT%TZ)"
