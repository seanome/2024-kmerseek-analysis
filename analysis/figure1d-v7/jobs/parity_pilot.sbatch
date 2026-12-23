#!/bin/bash
# Parity pilot: RC1 against the 0.6.0 release on the same index, same 200 shuffled queries,
# for one H/P and one 20-letter setting. Also times the release search alone, the search
# piped into reduce_regions.py, and the CSV size, to size the full runs.
#   sbatch --export=ALL,SETTING=hp_lehninger2.k15.c2 jobs/parity_pilot.sbatch
# Run from analysis/figure1d-v7 on Sherlock.
#SBATCH --job-name=fig1d-parity
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
: "${SETTING:?SETTING is required}"
CODE=$PWD
OUT="$SCRATCH/scope/results-scope40-v060-release-fig1d/pilot/$SETTING"
mkdir -p "$OUT"
read -r _ ALPHABET K PEN XDROP _ < <(awk -F'\t' -v s="$SETTING" '$1==s' settings_flags.tsv)
test -n "$PEN"
INDEX="$SCRATCH/scope/results-scope40-alphabet-ksize-v060/indexes/scope40.${ALPHABET}.k${K}.pr-same-from-region-length-scaled.kmerseek.rocksdb"
SHUF="$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040/runs/v060-figure-controls-shuffled/work/7f/569e863271c2e2638af224a5ee73fe/scope40.shuffled_k2_seed1.fa"
RC1="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
REL="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6.img"
ml purge; ml python/3.12.1
PY="$SCRATCH/venvs/nb275/bin/python"
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK POLARS_MAX_THREADS=$SLURM_CPUS_PER_TASK
W="$L_SCRATCH_JOB/w"; mkdir -p "$W"; cd "$W"
# Queries: the 200 pilot IDs, in the shuffled FASTA's order.
"$PY" "$CODE/bin/subset_fasta.py" --fasta "$SHUF" --ids "$CODE/pilot_queries_200.txt" --out pilot.fa
test -f "$INDEX/calibrated.C${PEN}"
COMMON=(search --alphabet "$ALPHABET" --ksize "$K" --query pilot.fa --target "$INDEX"
        --extend-mismatch-penalty "$PEN" --extend-xdrop "$XDROP" --ka-queries 0
        --chain-max-gap 30 --chain-max-shift 10 --pr-same-from region-length-scaled
        --threshold 0.0 --min-shared-kmers 2)
t() { /usr/bin/time -f "%e	%M" -o "$1" "${@:2}"; }
# RC1 with both Poisson pre-filters passing every pair: query p-value < 2 always holds.
t rc1.time apptainer exec "$RC1" kmerseek "${COMMON[@]}" --max-query-pvalue 2 > rc1.csv 2> rc1.log
t rel.time apptainer exec "$REL" kmerseek "${COMMON[@]}" --max-evalue inf > rel.csv 2> rel.log
# Search piped into the reducer, as the full runs will do.
/usr/bin/time -f "%e	%M" -o pipe.time bash -c "apptainer exec '$REL' kmerseek ${COMMON[*]} --max-evalue inf 2> pipe.log \
  | '$PY' '$CODE/bin/reduce_regions.py' --out-prefix '$OUT/release_reduced'; echo \${PIPESTATUS[@]} > pipe_status.txt"
[ "$(cat pipe_status.txt)" = "0 0" ] || { echo "search or reducer failed: $(cat pipe_status.txt)" >&2; exit 1; }
/usr/bin/time -f "%e	%M" -o reduce_only.time "$PY" "$CODE/bin/reduce_regions.py" --input rel.csv --out-prefix reduce_only
"$PY" "$CODE/bin/compare_parity.py" --rc1 rc1.csv --release rel.csv --setting "$SETTING" --out "$OUT/parity.json"
{
    printf 'what\tseconds\tmax_rss_kb\n'
    printf 'rc1_search\t%s\n' "$(cat rc1.time)"
    printf 'release_search\t%s\n' "$(cat rel.time)"
    printf 'release_search_into_reducer\t%s\n' "$(cat pipe.time)"
    printf 'reducer_alone_from_file\t%s\n' "$(cat reduce_only.time)"
} > "$OUT/timing.tsv"
{
    printf 'file\tbytes\trows\n'
    for f in rc1.csv rel.csv; do printf '%s\t%s\t%s\n' "$f" "$(stat -c %s $f)" "$(($(wc -l < $f) - 1))"; done
    gzip -c rel.csv > rel.csv.gz; printf 'rel.csv.gz\t%s\t-\n' "$(stat -c %s rel.csv.gz)"
} > "$OUT/sizes.tsv"
cp rc1.log rel.log pipe.log "$OUT/"
echo "pipe_status(search reducer)=$(cat pipe_status.txt)" > "$OUT/pipe_status.txt"
# Keep the release region rows of this small search for the direct-count check, when small.
if [ "$(stat -c %s rel.csv.gz)" -lt 3000000000 ]; then cp rel.csv.gz "$OUT/"; fi
cat "$OUT/timing.tsv" "$OUT/sizes.tsv" "$OUT/pipe_status.txt"
