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
#   PR_SAME   region (default), region-scaled, region-part-scaled, region-database or protein: where the search counts
#             (region-part-scaled: the first name of region-length-scaled, kmerseek PR 175; the patched binary takes this name; files are written as pr_same_region-length-scaled; uses the default index, so only its formula columns count)
#             (region-database: the region's counts with the database's composition; own index, as region-scaled)
#             Pr(same), the chance that two positions match, from: the run's own matching
#             residues, the same scaled by the overlap of the two proteins' compositions
#             (kmerseek PR 173), or the two whole proteins. region-scaled gets its own
#             index, fitted with it. protein uses the default index, whose fit was made
#             with region, so with protein read only the run and midp columns.
#   DATASET, DB, QUERIES, TASKS   another database than SCOPe40: a name for the files, the
#             database FASTA, the query FASTA (QUERY_SET is then only a label) and the
#             task list. Used for whole proteomes (tasks_proteome.tsv, queries from
#             prepare_proteome_queries.sbatch). Defaults give the SCOPe40 files as before.
#             Names must hold no comma: the search output is read as plain CSV. Cut each
#             FASTA header to its first word first (UniProt headers have commas).
# Four values are counted: run (region_run_evalue), midp (region_run_evalue_midp), fitted
# (region_run_fitted_evalue) and fitted_midp, fitted x (1 + Pr(same)^r_run) / 2: the fitted
# value moved halfway along the step that whole-number run lengths make.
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
DATASET=${DATASET:-scope40}
DB=${DB:-$SCOPE/scope40.ids.fa}
TASKS=${TASKS:-$HERE/tasks.tsv}
IFS=$'\t' read -r name alphabet ksize penalty _mem _time < <(sed -n "${LINE}p" "$TASKS")
xdrop=$(awk -v c="$penalty" 'BEGIN { printf "%.3f", 4 * c }')
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK POLARS_MAX_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT/indexes" "$OUT/controls"

if [ -n "${QUERIES:-}" ]; then
  queries=$QUERIES
else
  case "$QUERY_SET" in
    real) queries=$SCOPE/scope40.ids.fa ;;
    shuffled) queries=$HITLISTS/scope40.shuffled_k2_seed1.fa ;;
    *) echo "QUERY_SET must be real or shuffled, or give QUERIES" >&2; exit 1 ;;
  esac
fi
if [ "$EXACT" = 1 ]; then
  extension="--extend-mismatch-penalty 0"; mode=exact
else
  extension="--extend-mismatch-penalty $penalty --extend-xdrop $xdrop --ka-queries 0 --chain-max-gap 30 --chain-max-shift 10"
  mode=extended
fi
idx=$OUT/indexes/$DATASET.$alphabet.k$ksize.kmerseek.rocksdb
[ "$KA_NULL" = database ] || idx=$OUT/indexes/$DATASET.$alphabet.k$ksize.null_$KA_NULL.kmerseek.rocksdb
index_pr_same=region
case "$PR_SAME" in
  region-scaled|region-database)
    index_pr_same=$PR_SAME
    idx=${idx%.kmerseek.rocksdb}.pr_same_$PR_SAME.kmerseek.rocksdb ;;
esac
out=$OUT/controls/$name.$QUERY_SET.$mode.null_$KA_NULL
[ "$DATASET" = scope40 ] || out=$OUT/controls/$DATASET.$name.$QUERY_SET.$mode.null_$KA_NULL
[ "$PR_SAME" = region ] || out=$out.pr_same_$PR_SAME
# The patched binary takes the first name; write under the new one, which the figure scripts read.
[ "$PR_SAME" = region-part-scaled ] && out=${out%.pr_same_$PR_SAME}.pr_same_region-length-scaled
echo "$(date -Is) $out: $("$BIN" --version)"

if [ ! -f "$idx/index.log" ]; then
  command rm -rf "$idx"
  "$BIN" index --alphabet "$alphabet" --ksize "$ksize" --scaled 1 --input "$DB" \
      --output "$idx" --extend-mismatch-penalty "$penalty" --extend-xdrop "$xdrop" --ka-queries 500 \
      --ka-null "$KA_NULL" --pr-same-from "$index_pr_same" > "$idx.index.log" 2>&1
  mv "$idx.index.log" "$idx/index.log"
fi
grep -A3 "Fitting r_run" "$idx/index.log" || echo "no run fit lines in $idx/index.log"
# The pattern needs a digit: "Fitting r_run and K_run" also holds "r_run ". Runs before
# 2026-12-11 matched that line, got nothing, and used r_run = 1 in the mid-p factor.
r_run=$(grep -o 'r_run [0-9][0-9.]*' "$idx/index.log" | head -1 | cut -d' ' -f2 || true)
[ -n "$r_run" ] || { echo "no fitted r_run in $idx/index.log" >&2; exit 1; }
echo "r_run for fitted_midp: $r_run"

n_queries=$(grep -c '>' "$queries")
# A rerun that stops must not leave the earlier run's files under the same names.
command rm -f "$out.counts.tsv" "$out.counts.tsv.runs.tsv" "$out.hits_per_query.tsv" "$out.pairs.tsv.gz"
for score in run midp fitted fitted_midp; do command rm -f "$out.$score.evalue_check.tsv"; done
# shellcheck disable=SC2086
"$BIN" search --alphabet "$alphabet" --ksize "$ksize" --query "$queries" --target "$idx" $extension \
    --pr-same-from "$PR_SAME" --threshold 0.0 --min-shared-kmers 2 --max-query-pvalue 0.05 --min-region-score 1.3 \
    2> "$out.search.log" \
  | awk -F, -v OFS='\t' -v counts="$out.counts.tsv" -v n_queries="$n_queries" -v r_run="$r_run" '
      function smaller(a, b) { return (b == "" || (a != "" && a + 0 <= b + 0)) ? a : b }
      function tally(kind, column, value,    i) {
        if (value == "") return
        for (i = 1; i <= n_cut; i++) if (value + 0 <= cut[i]) n[kind, column, i]++ }
      function flush() {
        if (pair == "" || q == t) return
        # fitted_midp is computed here, so print would round it to 6 digits (OFMT) and a
        # pair just above a cut-off could fall under it in the files made from the pairs.
        print q, t, run, fitted, midp, (fitted_midp == "" ? "" : sprintf("%.17g", fitted_midp))
        for (c = 1; c <= 4; c++) tally("pairs", name[c], best[c]) }
      function read_row(    f, p) {
        f = $col["region_run_fitted_evalue"]; p = $col["region_pr_same"]
        value[1] = $col["region_run_evalue"]; value[2] = $col["region_run_evalue_midp"]; value[3] = f
        value[4] = (f == "" || p == "") ? "" : f * (1 + p ^ r_run) / 2 }
      BEGIN { n_cut = split("0.01 0.1 1 10 100", cut, " "); split("run midp fitted fitted_midp", name, " ") }
      NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i
                n_fields = NF
                # Every column read below: a missing name would give $"" , the whole row.
                n_need = split("query_name target_name region_run_evalue region_run_evalue_midp region_run_fitted_evalue region_pr_same", need, " ")
                for (i = 1; i <= n_need; i++) if (!(need[i] in col)) { print "no " need[i] " column" > "/dev/stderr"; bad = 1; exit 1 }
                next }
      # A comma inside a protein name would shift every column of its rows (the first
      # proteome run, 2026-12-11, counted such rows as hits): stop instead.
      NF != n_fields { print "row " NR " has " NF " fields, the header " n_fields ": a name with a comma?" > "/dev/stderr"; bad = 1; exit 1 }
      { p = $col["query_name"] SUBSEP $col["target_name"]
        if (p != pair) { flush(); pair = p; q = $col["query_name"]; t = $col["target_name"]; split("", best) }
        read_row()
        if (q != t) { for (c = 1; c <= 4; c++) tally("regions", name[c], value[c])
                      if ("region_pr_same" in col && "region_run_length" in col && $col["region_run_length"] != "")
                        runs[$col["region_run_length"] OFS sprintf("%.2f", $col["region_pr_same"])]++ }
        for (c = 1; c <= 4; c++) best[c] = smaller(best[c], value[c])
        run = best[1]; midp = best[2]; fitted = best[3]; fitted_midp = best[4] }
      # exit in a rule still runs END: stop here so a failed search writes no counts file.
      END { if (bad) exit 1
            flush()
            print "run_length", "pr_same", "n_regions" > (counts ".runs.tsv")
            for (key in runs) print key, runs[key] > (counts ".runs.tsv")
            print "counted", "column", "cutoff", "n", "per_query" > counts
            for (k = 1; k <= 2; k++) for (c = 1; c <= 4; c++) for (i = 1; i <= n_cut; i++) {
              kind = (k == 1) ? "regions" : "pairs"; column = name[c]
              print kind, column, cut[i], n[kind, column, i] + 0, (n[kind, column, i] + 0) / n_queries > counts } }' \
  | gzip > "$out.pairs.tsv.gz.tmp"
mv "$out.pairs.tsv.gz.tmp" "$out.pairs.tsv.gz"
tail -3 "$out.search.log"
cat "$out.counts.tsv"

# The spread behind per_query: how many queries have 0, 1, 2, ... pairs at or below 1.
zcat "$out.pairs.tsv.gz" | awk -F'\t' -v OFS='\t' -v n_queries="$n_queries" '
    BEGIN { split("run fitted midp fitted_midp", name, " ") }
    { for (c = 1; c <= 4; c++) if ($(c + 2) != "" && $(c + 2) + 0 <= 1) hits[c, $1]++ }
    END { print "score", "cutoff", "n_hits", "n_queries_with_that_many", "n_queries"
          for (key in hits) { split(key, part, SUBSEP); with[part[1]]++; hist[part[1], hits[key]]++
                              if (hits[key] > most[part[1]]) most[part[1]] = hits[key] }
          for (c = 1; c <= 4; c++) { print name[c], 1, 0, n_queries - with[c], n_queries
            for (h = 1; h <= most[c]; h++) if ((c, h) in hist) print name[c], 1, h, hist[c, h], n_queries } }' \
  > "$out.hits_per_query.tsv"

# Only the SCOPe40 benchmark queries have fold labels: not another database, not QUERIES.
if [ "$DATASET" = scope40 ] && [ -z "${QUERIES:-}" ] && [ "$QUERY_SET" = real ]; then
  for score in run midp fitted fitted_midp; do
    "$PY" "$HERE/../bin/scope40_curves.py" --domains "$HITLISTS/scope_domains.tsv" \
        --queries "$HERE/../../../data/tea_scope40_rocx_files/foldseek.rocx" \
        --hits "$out.pairs.tsv.gz" --columns query,target,run,fitted,midp,fitted_midp --score "$score" --lower-first \
        --name "$(basename "$out").$score" --outdir "$OUT/controls" --evalue-grid --only-new
  done
fi
echo "$(date -Is) done"
