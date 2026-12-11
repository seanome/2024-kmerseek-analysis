#!/bin/bash
# Controls for the pilot (search.sbatch): where do the missing chance hits go?
# One search per job, counted three ways at each E-value cut-off, for region_run_evalue and
# region_run_fitted_evalue, leaving out a query's hit on the domain it came from:
#   regions  CSV rows at or below the cut-off (what the fit counts)
#   pairs    query-target pairs whose smallest value is at or below it (what the benchmark counts)
# and, for real queries only, different-fold pairs per benchmark query (scope40_curves.py).
# Settings, by environment variable:
#   LINE      line of tasks.tsv
#   QUERY_SET real (default) or shuffled: each domain shuffled keeping its dipeptide counts
#             (results-scope40-hitlists/scope40.shuffled_k2_seed1.fa), so every hit is chance
#   EXACT     1 searches without extension, the setting the run fit is made in; default 0
#   KA_NULL   database (default, the pilot's index) or shuffled-dipeptide: what the
#             calibration queries are; another null gets its own index
#   PR_SAME   region (default) or protein: where the search counts Pr(same), the chance
#             that two positions match, from: the run's own matching residues, or the two
#             whole proteins. The stored fit was made with region, so with protein read
#             only the run column.
#   sbatch --mem=<memory> --time=<time> --export=ALL,LINE=<n>,QUERY_SET=shuffled,HERE=<this folder>,BIN=<kmerseek> controls.sbatch
# Memory and time: the pilot's searches peaked at 26.8 GB (hsdm17), 10.7 GB (hp_thomas_dill2)
# and 6.5 GB (protein20) and took 2 h 15 min, 22 min and 14 min.
#SBATCH --job-name=s40-run-fitted-ctl
#SBATCH --account=ayeletv
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/s40-run-fitted-ctl.%j.log
set -euo pipefail
# gcc/14.2.0: the binary was built with it and needs its libstdc++ to start.
ml python/3.12.1 gcc/14.2.0
HERE=${HERE:?the pilot_run_fitted folder}
BIN=${BIN:?path of the kmerseek binary}
LINE=${LINE:?line of tasks.tsv}
QUERY_SET=${QUERY_SET:-real}
EXACT=${EXACT:-0}
KA_NULL=${KA_NULL:-database}
PR_SAME=${PR_SAME:-region}
SCOPE=${SCOPE:-$SCRATCH/scope/results-scope40-alphabet-ksize-v050}
HITLISTS=${HITLISTS:-$SCRATCH/scope/results-scope40-hitlists}
OUT=${OUT:-$HITLISTS/run_fitted_pilot}
PY=${PY:-$SCRATCH/venvs/nb275/bin/python}
IFS=$'\t' read -r name alphabet ksize penalty _mem _time < <(sed -n "${LINE}p" "$HERE/tasks.tsv")
xdrop=$(awk -v c="$penalty" 'BEGIN { printf "%.3f", 4 * c }')
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK POLARS_MAX_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT/indexes" "$OUT/controls"

case "$QUERY_SET" in
  real) queries=$SCOPE/scope40.ids.fa ;;
  shuffled) queries=$HITLISTS/scope40.shuffled_k2_seed1.fa ;;
  *) echo "QUERY_SET must be real or shuffled" >&2; exit 1 ;;
esac
if [ "$EXACT" = 1 ]; then
  extension="--extend-mismatch-penalty 0"; mode=exact
else
  extension="--extend-mismatch-penalty $penalty --extend-xdrop $xdrop --ka-queries 0 --chain-max-gap 30 --chain-max-shift 10"
  mode=extended
fi
idx=$OUT/indexes/scope40.$alphabet.k$ksize.kmerseek.rocksdb
[ "$KA_NULL" = database ] || idx=$OUT/indexes/scope40.$alphabet.k$ksize.null_$KA_NULL.kmerseek.rocksdb
out=$OUT/controls/$name.$QUERY_SET.$mode.null_$KA_NULL
[ "$PR_SAME" = region ] || out=$out.pr_same_$PR_SAME
echo "$(date -Is) $out: $("$BIN" --version)"

if [ ! -f "$idx/index.log" ]; then
  command rm -rf "$idx"
  "$BIN" index --alphabet "$alphabet" --ksize "$ksize" --scaled 1 --input "$SCOPE/scope40.ids.fa" \
      --output "$idx" --extend-mismatch-penalty "$penalty" --extend-xdrop "$xdrop" --ka-queries 500 \
      --ka-null "$KA_NULL" > "$idx.index.log" 2>&1
  mv "$idx.index.log" "$idx/index.log"
fi
grep -A3 "Fitting r_run" "$idx/index.log" || echo "no run fit lines in $idx/index.log"

n_queries=$(grep -c '>' "$queries")
# shellcheck disable=SC2086
"$BIN" search --alphabet "$alphabet" --ksize "$ksize" --query "$queries" --target "$idx" $extension \
    --pr-same-from "$PR_SAME" --threshold 0.0 --min-shared-kmers 2 --max-query-pvalue 0.05 --min-region-score 1.3 \
    2> "$out.search.log" \
  | awk -F, -v OFS='\t' -v counts="$out.counts.tsv" -v n_queries="$n_queries" '
      function smaller(a, b) { return (b == "" || (a != "" && a + 0 <= b + 0)) ? a : b }
      function tally(kind, column, value,    i) {
        if (value == "") return
        for (i = 1; i <= n_cut; i++) if (value + 0 <= cut[i]) n[kind, column, i]++ }
      function flush() {
        if (pair == "" || q == t) return
        print q, t, run, fitted
        tally("pairs", "run", run); tally("pairs", "fitted", fitted) }
      BEGIN { n_cut = split("0.01 0.1 1 10 100", cut, " ") }
      NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i
                if (!("region_run_fitted_evalue" in col)) { print "no region_run_fitted_evalue column" > "/dev/stderr"; bad = 1; exit 1 }
                next }
      { p = $col["query_name"] SUBSEP $col["target_name"]
        if (p != pair) { flush(); pair = p; q = $col["query_name"]; t = $col["target_name"]; run = ""; fitted = "" }
        if (q != t) { tally("regions", "run", $col["region_run_evalue"]); tally("regions", "fitted", $col["region_run_fitted_evalue"])
                      if ("region_pr_same" in col && "region_run_length" in col && $col["region_run_length"] != "")
                        runs[$col["region_run_length"] OFS sprintf("%.2f", $col["region_pr_same"])]++ }
        run = smaller(run, $col["region_run_evalue"]); fitted = smaller(fitted, $col["region_run_fitted_evalue"]) }
      # exit in a rule still runs END: stop here so a failed search writes no counts file.
      END { if (bad) exit 1
            flush()
            print "run_length", "pr_same", "n_regions" > (counts ".runs.tsv")
            for (key in runs) print key, runs[key] > (counts ".runs.tsv")
            print "counted", "column", "cutoff", "n", "per_query" > counts
            for (k = 1; k <= 2; k++) for (c = 1; c <= 2; c++) for (i = 1; i <= n_cut; i++) {
              kind = (k == 1) ? "regions" : "pairs"; column = (c == 1) ? "run" : "fitted"
              print kind, column, cut[i], n[kind, column, i] + 0, (n[kind, column, i] + 0) / n_queries > counts } }' \
  | gzip > "$out.pairs.tsv.gz.tmp"
mv "$out.pairs.tsv.gz.tmp" "$out.pairs.tsv.gz"
tail -3 "$out.search.log"
cat "$out.counts.tsv"

if [ "$QUERY_SET" = real ]; then
  for score in run fitted; do
    "$PY" "$HERE/../bin/scope40_curves.py" --domains "$HITLISTS/scope_domains.tsv" \
        --queries "$HERE/../../../data/tea_scope40_rocx_files/foldseek.rocx" \
        --hits "$out.pairs.tsv.gz" --columns query,target,run,fitted --score "$score" --lower-first \
        --name "$(basename "$out").$score" --outdir "$OUT/controls" --evalue-grid --only-new
  done
fi
echo "$(date -Is) done"
