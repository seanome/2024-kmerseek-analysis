#!/bin/bash
# Pilot for kmerseek PR 173: does the fitted run E-value of 1 mean about one different-fold
# hit per query on SCOPe40? One search per job, the same commands as the 0.5.0 run
# (scope40-alphabet-ksize-v040/main.nf, kmerseekIndex and searchAndScore), with the binary
# built by build_kmerseek.sbatch:
#   1. build the index, which now also fits and stores K_run and r_run;
#   2. search all 15,177 domains against it and keep, for each query-target pair, the
#      smallest region_run_evalue and the smallest region_run_fitted_evalue;
#   3. count different-fold hits per query at each E-value cut-off for both columns
#      (bin/scope40_curves.py --evalue-grid, the measure of PR 232).
# One job per line of tasks.tsv (name, alphabet, k, mismatch penalty, memory, time):
#   sbatch --mem=<memory> --time=<time> --export=ALL,LINE=<n>,HERE=<this folder>,BIN=<kmerseek> search.sbatch
# Memory and time, from the 0.5.0 run's trace (2 CPUs, search and scoring together):
# hsdm17 k4 c_max 70.5 GB and 3 h 50 min; hp_thomas_dill2 k16 c2 20.1 GB and 44 min;
# protein20 k4 c_max 13.8 GB and 36 min. Index builds peaked at 0.9 GB and took up to 20 min
# with one fit; this build makes two.
#SBATCH --job-name=s40-run-fitted
#SBATCH --account=ayeletv
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/s40-run-fitted.%j.log
set -euo pipefail
# gcc/14.2.0: the binary was built with it and needs its libstdc++ to start.
ml python/3.12.1 gcc/14.2.0
HERE=${HERE:?the pilot_run_fitted folder}
BIN=${BIN:?path of the kmerseek binary}
LINE=${LINE:?line of tasks.tsv}
SCOPE=${SCOPE:-$SCRATCH/scope/results-scope40-alphabet-ksize-v050}
OUT=${OUT:-$SCRATCH/scope/results-scope40-hitlists/run_fitted_pilot}
PY=${PY:-$SCRATCH/venvs/nb275/bin/python}
IFS=$'\t' read -r name alphabet ksize penalty _mem _time < <(sed -n "${LINE}p" "$HERE/tasks.tsv")
xdrop=$(awk -v c="$penalty" 'BEGIN { printf "%.3f", 4 * c }')
# The 0.5.0 run's search filters. OPEN=1 lets every region through instead, to see how many
# chance hits those filters remove before the E-value is counted; its outputs end in .open.
filters="--threshold 0.0 --min-shared-kmers 2 --max-query-pvalue 0.05 --min-region-score 1.3"
out_name=$name
if [ "${OPEN:-0}" = 1 ]; then
  filters="--threshold 0.0 --min-shared-kmers 1 --max-query-pvalue 1 --min-region-score 0"
  out_name=$name.open
fi
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK POLARS_MAX_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT/indexes" "$OUT/hits" "$OUT/evalue_check"
idx=$OUT/indexes/scope40.$alphabet.k$ksize.kmerseek.rocksdb
echo "$(date -Is) $name: $("$BIN" --version), penalty $penalty, give-up margin $xdrop"

if [ ! -f "$idx/index.log" ]; then
  command rm -rf "$idx"
  "$BIN" index --alphabet "$alphabet" --ksize "$ksize" --scaled 1 --input "$SCOPE/scope40.ids.fa" \
      --output "$idx" --extend-mismatch-penalty "$penalty" --extend-xdrop "$xdrop" --ka-queries 500 \
      > "$OUT/indexes/$name.index.log" 2>&1
  mv "$OUT/indexes/$name.index.log" "$idx/index.log"
fi
grep -A3 "Fitting r_run" "$idx/index.log" || echo "no run fit lines in $idx/index.log"

# One row per query-target pair: the smallest of each E-value over the pair's regions. A
# pair's regions are written one after another, and scope40_curves.py takes the smallest
# again, so a pair split in two here is still counted once.
hits=$OUT/hits/$out_name.run_fitted.tsv.gz
"$BIN" search --alphabet "$alphabet" --ksize "$ksize" --query "$SCOPE/scope40.ids.fa" --target "$idx" \
    --extend-mismatch-penalty "$penalty" --extend-xdrop "$xdrop" --ka-queries 0 \
    --chain-max-gap 30 --chain-max-shift 10 \
    $filters \
    2> "$OUT/hits/$out_name.search.log" \
  | awk -F, -v OFS='\t' '
      function smaller(a, b) { return (b == "" || (a != "" && a + 0 <= b + 0)) ? a : b }
      function flush() { if (pair != "") print q, t, run, fitted }
      NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i
                if (!("region_run_fitted_evalue" in col)) { print "no region_run_fitted_evalue column" > "/dev/stderr"; exit 1 }
                next }
      { p = $col["query_name"] SUBSEP $col["target_name"]
        if (p != pair) { flush(); pair = p; q = $col["query_name"]; t = $col["target_name"]; run = ""; fitted = "" }
        run = smaller(run, $col["region_run_evalue"]); fitted = smaller(fitted, $col["region_run_fitted_evalue"]) }
      END { flush() }' \
  | gzip > "$hits.tmp"
mv "$hits.tmp" "$hits"
tail -4 "$OUT/hits/$out_name.search.log"
echo "$(date -Is) $(zcat "$hits" | wc -l) pair rows in $hits"

for score in run fitted; do
  "$PY" "$HERE/../bin/scope40_curves.py" --domains "$SCRATCH/scope/results-scope40-hitlists/scope_domains.tsv" \
      --queries "$HERE/../../../data/tea_scope40_rocx_files/foldseek.rocx" \
      --hits "$hits" --columns query,target,run,fitted --score "$score" --lower-first \
      --name "$out_name.$score" --outdir "$OUT/evalue_check" --evalue-grid --only-new
done
echo "$(date -Is) done"
