#!/bin/bash
#SBATCH --job-name=qfo06-shared-224
#SBATCH --partition=hns
#SBATCH --cpus-per-task=16
#SBATCH --mem=384G
#SBATCH --time=48:00:00
set -euo pipefail
repo=${SLURM_SUBMIT_DIR:?}
out=${1:?Pilot output directory required}
base="$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data"
module load devel python/3.12.1 biology nextflow/25.04.7
python3 "$repo/scripts/benchmark_grid.py" --check
export NXF_OPTS='-Xms512m -Xmx4g -XX:ActiveProcessorCount=2'
export TMPDIR="${L_SCRATCH_JOB:?}"
export POLARS_MAX_THREADS=2
nf=/share/software/user/open/nextflow/25.04.7/bin/nextflow
mkdir -p "$out"
if [[ -f "$out/mouse_vs_human/region-retention-prepared.json" ]]; then
    echo 'This run has prepared or completed region cleanup; inspect its saved retention records before resuming.' >&2
    exit 1
fi
combos=$(python3 -c 'import json,sys; print(",".join(f"{a}:{k}" for a,k in json.load(open(sys.argv[1]))))' "$repo/scripts/qfo06-cross-species/settings_scope.json")
# A failed retry must never retain a previous PASS marker.
command rm -f "$out/validation.status"
for pair in mouse_vs_human; do
    command rm -f "$out/$pair/validation.json"
done
printf '%s\n' "$SLURM_JOB_ID" > "$out/validation-attempt.txt"
python3 "$repo/scripts/qfo06-cross-species/plan.py" --registry "$repo/nextflow-runs/qfo-pfam-region-benchmark/assets/qfo_species.tsv" --data "$base" --out "$out/plan"
for pair in mouse:human; do
    query=${pair%:*}
    target=${pair#*:}
    launch="$out/${query}_vs_${target}"
    mkdir -p "$launch"
    cd "$launch"
    # Daily trace names can be overwritten on a same-day resume.
    for trace in qfo_pfam_region.*.trace.txt; do
        if [[ -f "$trace" ]]; then
            command cp "$trace" "history-${SLURM_JOB_ID}-${trace}"
        fi
    done
    "$nf" run "$repo/nextflow-runs/qfo-pfam-region-benchmark/main.nf" -profile sherlock \
      -c "$repo/scripts/qfo06-cross-species/expanded.config" -resume \
      --cross_species true --query_species "$query" --target_species "$target" \
      --kmerseek_image docker.io/olgabot/kmerseek@sha256:f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2 \
      --kmerseek_combos "$combos" --kmerseek_extend true --kmerseek_unmeasured_penalty 2 \
      --skip_baselines true --skip_multiqc true --skip_metapredict true \
      --run_hmmscan false --swissprot_dat "$out/NO_SWISSPROT" \
      --qfo_dir "$base/qfo" --annotations "$base/annotations" --structures "$out/NO_STRUCTURES" \
      --outdir "$launch/results" --db_cache "$launch/cache" --kmerseek_index_cache "$launch/indexes" \
      --pr_same_from region-length-scaled --query_set_label "full $query QfO proteome" \
      --kmerseek_time_hours 8 --kmerseek_memory_max '128 GB' \
      --score_memory_max '192 GB' --score_memory_retry_max '192 GB' \
      --queue_size 12 --max_forks 12
    apptainer exec --bind "$SCRATCH:$SCRATCH" \
      "$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2.img" \
      python3 "$repo/scripts/qfo06-cross-species/check_pair.py" "$launch" "$query" "$target" \
      --settings-json "$repo/scripts/qfo06-cross-species/settings_scope.json"
    apptainer exec --bind "$SCRATCH:$SCRATCH" \
      "$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2.img" \
      python3 "$repo/scripts/qfo06-cross-species/discard_regions.py" "$launch"
done
printf 'PASS\n' > "$out/validation.status"
