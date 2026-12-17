#!/bin/bash
set -euo pipefail
: "${SCRATCH:?}" "${SLURM_ARRAY_TASK_ID:?}" "${SLURM_JOB_ID:?}"
repo=${SLURM_SUBMIT_DIR:?Submit from the source checkout root}
# A compute-node tmux session provides the same live Nextflow view as make watch.
if [ "${NF_IN_TMUX:-0}" != 1 ]; then
    sock="/tmp/qfo06-${SLURM_JOB_ID}"
    status_file="${SLURM_SUBMIT_DIR}/.qfo06-${SLURM_JOB_ID}.status"
    printf -v command 'env NF_IN_TMUX=1 NF_STATUS_FILE=%q bash %q' "$status_file" "$repo/scripts/qfo06-full/run-species.sh"
    tmux -S "$sock" new-session -d -s nextflow "$command"
    trap 'tmux -S "$sock" send-keys -t nextflow C-c 2>/dev/null || true' TERM
    while tmux -S "$sock" has-session -t nextflow 2>/dev/null; do
        sleep 20 & wait $! || true
    done
    test -f "$status_file" || exit 1
    exit "$(cat "$status_file")"
fi
trap 'status=$?; printf "%s\n" "$status" > "$NF_STATUS_FILE"' EXIT

base="$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark"
runroot="$SCRATCH/qfo06-full-proteome-20261216"
species=(mouse chicken zebrafish ciona fly worm yeast arabidopsis ecoli)
target=${species[$SLURM_ARRAY_TASK_ID]}
launch="$runroot/$target"
mkdir -p "$launch"
cd "$launch"
module load biology nextflow
export NXF_OPTS='-Xms1g -Xmx8g -XX:ActiveProcessorCount=4'
export TMPDIR="${L_SCRATCH_JOB:-$launch/tmp}"
mkdir -p "$TMPDIR"
python3 "$repo/scripts/qfo06-full/prepare.py" --output "$launch" --target "$target"
# Run all short tasks within this one allocation; no per-index Slurm jobs.
set +e
/share/software/user/open/nextflow/25.04.7/bin/nextflow run "$repo/nextflow-runs/qfo-pfam-region-benchmark/main.nf" -profile sherlock -c "$repo/scripts/qfo06-full/batch.config" -resume \
 --kmerseek_image docker.io/olgabot/kmerseek:0.6.0-rc1-py \
 --kmerseek_combos "$(cat settings.txt)" --kmerseek_extend true \
 --skip_baselines true --skip_foldseek true --skip_folddisco true --skip_reseek true --skip_prostt5 true --skip_multiqc true --run_hmmscan false \
 --qfo_dir "$base/data/qfo" --annotations "$base/data/annotations" --structures "$base/data/structures" \
 --outdir "$launch/results" --db_cache "$launch/cache" --kmerseek_index_cache "$launch/indexes" \
 --target_species "$target" --hgnc_file "$base/data/covariates/hgnc_complete_set.txt" \
 --omega_file "$base/data/covariates/omega_results.tsv" --swissprot_dat "$base/data/uniprot_sprot.dat.gz" \
 --pfamn_dir "$base/data/pfamn" --pr_same_from region-length-scaled \
 --query_set_label 'full human QFO proteome, 20600 proteins' \
 --kmerseek_time_hours 12 --kmerseek_memory_max "${QFO_TASK_MEMORY_GB:-128} GB" --score_memory_max "${QFO_TASK_MEMORY_GB:-128} GB" --score_memory_retry_max "${QFO_TASK_MEMORY_GB:-128} GB" \
 --queue_size 32 --max_forks 32
status=$?
printf '%s\n' "$status" > workflow.exitcode
exit "$status"
