#!/bin/bash
set -euo pipefail
: "${SCRATCH:?}" "${SLURM_SUBMIT_DIR:?}" "${SLURM_JOB_ID:?}"
repo=$SLURM_SUBMIT_DIR
pipeline="$repo/nextflow-runs/invertebrate-dark-set"
old="$SCRATCH/2024-kmerseek-invertebrate-dark-set-0.4/nextflow-runs/invertebrate-dark-set"
launch="$SCRATCH/dark-clade-06-20261216/pilot"
mkdir -p "$launch/measured"
cd "$launch"
module load biology nextflow
export NXF_OPTS='-Xms1g -Xmx12g -XX:ActiveProcessorCount=4'
# Measure first-attempt resources from the completed run's actual logs and task scripts.
python3 "$pipeline/tools/index-memory-table" "$old/runs/ladder-0.4-midi" > measured/kmerseek_index_memory_measured.tsv
python3 "$pipeline/tools/index-memory-table" --searches "$old/runs/ladder-0.4-midi" > measured/kmerseek_search_memory_measured.tsv
python3 "$pipeline/tools/index-memory-table" --searches --times "$old/runs/ladder-0.4-midi" > measured/kmerseek_search_time_measured.tsv
query="$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo/Eukaryota/UP000005640_9606.fasta"
awk '/^>/{n++} n>1000{exit} {print}' "$query" > human-first1000.fasta
[ "$(grep -c '^>' human-first1000.fasta)" -eq 1000 ]
# Compatibility pilot only: new indexes, new baseline hits, and no 0.4 result reuse.
set +e
/share/software/user/open/nextflow/25.04.7/bin/nextflow run "$pipeline/main.nf" -profile sherlock -c "$repo/scripts/dark-clade-06/pilot.config" -resume \
 --species human --query_fasta "$launch/human-first1000.fasta" \
 --qfo_dir "$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo" \
 --swissprot_dat "$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/uniprot_sprot.dat.gz" \
 --reference_cache "$SCRATCH/invertebrate-dark-set/reference" \
 --outdir "$launch/results" --with_kmerseek true --kmerseek_measured_dir "$launch/measured" \
 --kmerseek_image docker.io/olgabot/kmerseek:0.6.0-rc1-py --run_tag dark-clade-06-pilot \
 --kmerseek_alphabets protein20:7,dayhoff6:12,hp_thomas_dill2:30 \
 --kmerseek_scaled 10 --kmerseek_extension extend --kmerseek_mismatch_penalty opt \
 --kmerseek_lowcomp false --pr_same_from region-length-scaled --max_forks 32 --queue_size 32
status=$?
printf '%s\n' "$status" > workflow.exitcode
exit "$status"
