#!/bin/bash
# Composition-rule study: one array task per line of composition/tasks.tsv (query set, setting,
# Pr(same) rule). The search flags are main.nf's searchReduce, except the index (built per rule by
# composition_indexes.sbatch) and --pr-same-from. Every region goes straight into
# reduce_regions_lc.py, which writes reduce_regions.py's tables unchanged plus the region-length and
# low-complexity tables. No region CSV is written to disk.
#
# Submit from the clone's top folder, one array per setting so each gets its own memory and time:
# Memory and time from the RC1 peaks in tasks_primary.tsv (rc1_max_peak_gb, rc1_max_realtime_h), plus margin:
#   sbatch --array=1-8   --mem=40G  --time=02:00:00 analysis/figure1d-v7/jobs/composition_search.sbatch   # hp_lehninger2.k15 (29.7 GB, 1.2 h)
#   sbatch --array=9-16  --mem=16G  --time=01:00:00 analysis/figure1d-v7/jobs/composition_search.sbatch   # gbmr4.k13 (11.1 GB, 0.4 h)
#   sbatch --array=17-24 --mem=20G  --time=01:00:00 analysis/figure1d-v7/jobs/composition_search.sbatch   # protein20.k4 (14.1 GB, 0.6 h)
#   sbatch --array=25-32 --mem=110G --time=10:00:00 analysis/figure1d-v7/jobs/composition_search.sbatch   # dayhoff6.k6 (84.3 GB, 6.9 h)
# A PILOT=200 environment variable searches only the 200 pilot queries, into composition-rules/pilot.
#SBATCH --job-name=fig1d-comp-search
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --output=/scratch/users/olgabot/fig1d-v7-lowcomplexity/logs/%x.%A_%a.out
set -euo pipefail
repo=$SLURM_SUBMIT_DIR
code=$repo/analysis/figure1d-v7
line=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$code/composition/tasks.tsv")
IFS=$'\t' read -r query_set setting alphabet ksize penalty xdrop rule <<< "$line"
BASE=$SCRATCH/scope/results-scope40-v060-release-fig1d
IDX=$BASE/composition-rules/indexes/scope40.$alphabet.k$ksize.pr-same-from-$rule.kmerseek.rocksdb
FA=$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope40.ids.fa
IMG=$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6.img
PY=$GROUP_HOME/olgabot/envs/fig1d-lowcomplexity/bin/python
QUERY=$BASE/inputs/queries.$query_set.fa
OUT=$BASE/composition-rules/searches/$rule/$query_set
if [ -n "${PILOT:-}" ]; then
    OUT=$BASE/composition-rules/pilot/$rule/$query_set
    mkdir -p "$OUT"
    "$PY" "$code/bin/subset_fasta.py" --fasta "$QUERY" --ids "$code/pilot_queries_200.txt" --out "$OUT/$setting.queries.fa"
    QUERY=$OUT/$setting.queries.fa
fi
case $query_set in real) labels=real ;; shuffled_seed1) labels=shuffled ;; *) echo "no SEG labels for $query_set" >&2; exit 1 ;; esac
mkdir -p "$OUT"
cd "$OUT"
# An older good run must not pass for this one if this task is killed or fails its checks.
command rm -f "$setting.status" "$setting.fit.txt" "$setting.summary.json" "$setting.lc_summary.json"
test -e "$IDX.done"
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK POLARS_MAX_THREADS=4
echo "task $SLURM_ARRAY_TASK_ID: $query_set $setting $rule on $(hostname), commit $(cd "$repo" && git rev-parse HEAD)" > "$setting.task.txt"
t0=$(date +%s)
set +e
apptainer exec "$IMG" kmerseek search --alphabet "$alphabet" --ksize "$ksize" \
    --query "$QUERY" --target "$IDX" \
    --extend-mismatch-penalty "$penalty" --extend-xdrop "$xdrop" --ka-queries 0 \
    --chain-max-gap 30 --chain-max-shift 10 --pr-same-from "$rule" \
    --threshold 0.0 --min-shared-kmers 2 --max-evalue inf 2> "$setting.log" \
  | "$PY" "$code/bin/reduce_regions_lc.py" --out-prefix "$setting" --alphabet "$alphabet" --rule "$rule" \
        --query-fasta "$QUERY" --target-fasta "$FA" --query-set "$labels" \
        --labels-dir "$repo/data/figure1d-v7/lowcomplexity/labels"
status=("${PIPESTATUS[@]}")
set -e
echo "kmerseek=${status[0]} reducer=${status[1]} seconds=$(( $(date +%s) - t0 ))" > "$setting.status"
[ "${status[0]}" -eq 0 ] && [ "${status[1]}" -eq 0 ] || exit 1
rows=$(grep -m1 'Total CSV rows:' "$setting.log" | awk '{print $NF}')
"$PY" -c "import json,sys; s=json.load(open('$setting.summary.json')); sys.exit(0 if s['rows_read']==int('$rows') else 'row count mismatch')"
{ grep -m1 'Karlin-Altschul' "$setting.log" || echo 'no Karlin-Altschul line'; } > "$setting.fit.txt"
cat "$setting.status" "$setting.fit.txt"
