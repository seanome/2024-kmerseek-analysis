#!/bin/bash
# Composition-rule study: one SCOPe40 index per setting and Pr(same) rule, built with the release
# image. kmerseek keeps fits for one rule per index (`calibrate` refuses another rule, main.rs:697-716),
# and the shared indexes store region-length-scaled only, so the other rules need their own index.
# The shared indexes are never opened for writing. region-length-scaled is built again here too, so
# every rule is searched the same way, and its fit is compared with the shared index's stored fit.
#
# Same command as the v060 pipeline's kmerseekIndex (2024-kmerseek-analysis 3e41efcc,
# nextflow-runs/scope40-alphabet-ksize-v040/main.nf:369-393): --scaled 1, 500 fit queries (all four
# settings have at most 30 bits per seed), x-drop 4 C, fit at the setting's penalty only.
#
# Submit from the clone's top folder:  sbatch analysis/figure1d-v7/jobs/composition_indexes.sbatch
#SBATCH --job-name=fig1d-comp-index
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/users/olgabot/fig1d-v7-lowcomplexity/logs/%x.%j.out
set -euo pipefail
repo=$SLURM_SUBMIT_DIR
tasks=$repo/analysis/figure1d-v7/composition/indexes.tsv
BASE=$SCRATCH/scope/results-scope40-v060-release-fig1d/composition-rules
OUT=$BASE/indexes
FA=$SCRATCH/scope/results-scope40-alphabet-ksize-v060/scope40.ids.fa
SHARED=$SCRATCH/scope/results-scope40-alphabet-ksize-v060/indexes
IMG=$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6.img
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p "$OUT"
{
    echo "repo commit: $(cd "$repo" && git rev-parse HEAD)"
    echo "image: $IMG"
    apptainer exec "$IMG" kmerseek --version
    md5sum "$FA"
} > "$OUT/versions.txt"
tail -n +2 "$tasks" | while IFS=$'\t' read -r setting alphabet ksize penalty xdrop rule; do
    idx=$OUT/scope40.$alphabet.k$ksize.pr-same-from-$rule.kmerseek.rocksdb
    if [ -e "$idx.done" ]; then echo "skip $idx (done)"; continue; fi
    rm -rf "$idx"
    t0=$(date +%s)
    apptainer exec "$IMG" kmerseek index --alphabet "$alphabet" --ksize "$ksize" --scaled 1 \
        --input "$FA" --output "$idx" --pr-same-from "$rule" \
        --extend-mismatch-penalty "$penalty" --extend-xdrop "$xdrop" \
        --ka-queries 500 --ka-survival-out "$OUT/ka_survival.$alphabet.k$ksize.$rule.C$penalty.csv" \
        > "$idx.index.log" 2>&1
    echo "$setting $rule $(( $(date +%s) - t0 )) s" >> "$OUT/build_seconds.txt"
    chmod -R a-w "$idx"; chmod u+w "$idx"
    touch "$idx.done"
done
# One line per index: the fit kmerseek stored (or why it stored none), and the shared index's fit
# for region-length-scaled at the same penalty.
{
    printf 'setting\trule\tfit_line\n'
    tail -n +2 "$tasks" | while IFS=$'\t' read -r setting alphabet ksize penalty xdrop rule; do
        idx=$OUT/scope40.$alphabet.k$ksize.pr-same-from-$rule.kmerseek.rocksdb
        line=$(grep -m1 -E 'fitted now|too few to fit|nothing stored' "$idx.index.log" || echo 'no fit line')
        printf '%s\t%s\t%s\n' "$setting" "$rule" "$line"
    done
} > "$OUT/fits.tsv"
tail -n +2 "$tasks" | while IFS=$'\t' read -r setting alphabet ksize penalty xdrop rule; do
    [ "$rule" = region-length-scaled ] || continue
    mine=$OUT/ka_survival.$alphabet.k$ksize.$rule.C$penalty.csv
    theirs=$SHARED/scope40.$alphabet.k$ksize.pr-same-from-region-length-scaled.kmerseek.rocksdb/ka_survival.C$penalty.csv
    if cmp -s "$mine" "$theirs"; then r=identical; else r=DIFFERENT; fi
    echo "$setting region-length-scaled fit vs shared index: $r"
done > "$OUT/rls_fit_vs_shared.txt"
cat "$OUT/fits.tsv" "$OUT/rls_fit_vs_shared.txt" "$OUT/build_seconds.txt"
