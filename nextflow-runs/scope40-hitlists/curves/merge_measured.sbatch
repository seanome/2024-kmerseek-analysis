#!/bin/bash
# The eight kmerseek 0.5.0 searches of the SCOPe40 Results draft merged into one hit list, by
# reported E-value and by measured different-fold hits per query (bin/scope40_merge_measured.py).
# Launch with `make merge-measured-sbatch`.
# Memory and time are from job 55165134 (2026-12-08), which ran this script on the same
# eight tables (581 million pairs, 66.7 million kept after merging) with 16 CPUs: peak
# 45.2 GB, 20 min 30 s. The ask is that plus about 40% for memory and three times for time.
#SBATCH --job-name=scope40_merge_measured
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1:00:00
set -euo pipefail
ml python/3.12.1
HERE=${HERE:?set by make merge-measured-sbatch}
OUT=${OUT:?set by make merge-measured-sbatch}
PAIRS=${PAIRS:?set by make merge-measured-sbatch}
export POLARS_MAX_THREADS=16
search=()
for s in hsdm17.k4.c_max sdm12.k5.c_max mmseqs12.k5.c_max protein20.k4.c_max dayhoff6.k6.c_max \
         uniprot18.k4.c_max wass14.k4.c_max hp_thomas_dill2.k16.c2; do
    search+=(--search "$s=$PAIRS/$s.pairs.parquet")
done
"$SCRATCH/venvs/nb275/bin/python" "$HERE/bin/scope40_merge_measured.py" --domains "$OUT/scope_domains.tsv" \
    --queries "$HERE/../../data/tea_scope40_rocx_files/foldseek.rocx" "${search[@]}" \
    --score region_evalue --seeds 1,2,3 --outdir "$OUT/merged_measured"
