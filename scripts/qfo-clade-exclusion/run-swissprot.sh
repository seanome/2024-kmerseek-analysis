#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a Slurm allocation}" "${SCRATCH:?}"
code=${1:?committed clade-exclusion source}
workflow=${2:?pinned legacy workflow directory}
root=${3:?launch root}
module load devel python/3.12.1 biology nextflow/25.04.7
python3 "$code/../benchmark_grid.py" --check
python3 "$code/swissprot_preflight.py" --code "$code" --root "$root" \
  --taxonomy "$SCRATCH/pfam-clade-20261217/inputs" \
  --qfo "$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo" \
  --trace-root "$SCRATCH/2024-kmerseek-invertebrate-dark-set/nextflow-runs/invertebrate-dark-set" \
  --trace-root "$SCRATCH/2024-kmerseek-invertebrate-dark-set-0.4/nextflow-runs/invertebrate-dark-set/runs"
python3 - "$workflow" "$root/workflow-kmer06" "$code" <<'PY'
from pathlib import Path
import shutil
import sys
source, target, code = map(Path, sys.argv[1:])
if not target.exists():
    shutil.copytree(source.parent, target / 'nextflow-runs')
pipeline = target / 'nextflow-runs/invertebrate-dark-set'
main = pipeline / 'main.nf'
text = main.read_text()
def patch(text, old, new):
    # Skip when already applied (reruns); otherwise the upstream text must match exactly once.
    if new in text:
        return text
    if text.count(old) != 1:
        sys.exit(f"upstream main.nf changed; expected one match for: {old[:80]!r}")
    return text.replace(old, new)
# Missing measured optimal penalties use SCOPe's fixed C=2 arm.
text = patch(text, "def hasOptimalPenalty(String alphabet) { kappaTable()[alphabet] != null }", "def hasOptimalPenalty(String alphabet) { true }")
text = patch(text, "    if (kappa == null) {", "    if (kappa == null) return '2'\n    if (kappa == null) {")
old = '--swissprot-dat ${swissprot}'
new = '--taxon-manifest ${params.taxon_manifest} ' + old
if new not in text:
    assert text.count(old) == 1
    text = text.replace(old, new)
text = patch(text, "lcs.collectMany { lc -> sc_for.collect", "(a == 'cys2' ? ['true'] : lcs).collectMany { lc -> sc_for.collect")
main.write_text(text)
shutil.copyfile(code / 'build_taxon_reference.py', pipeline / 'bin/build_clade_excluded_reference.py')
PY
workflow="$root/workflow-kmer06/nextflow-runs/invertebrate-dark-set"
mkdir -p "$root/measured"
history="$SCRATCH/2024-kmerseek-invertebrate-dark-set-0.4/nextflow-runs/invertebrate-dark-set/runs/ladder-0.4-midi"
python3 "$workflow/tools/index-memory-table" "$history" > "$root/measured/kmerseek_index_memory_measured.tsv"
python3 "$workflow/tools/index-memory-table" --searches "$history" > "$root/measured/kmerseek_search_memory_measured.tsv"
python3 "$workflow/tools/index-memory-table" --searches --times "$history" > "$root/measured/kmerseek_search_time_measured.tsv"
cat > "$root/kmer06.config" <<EOF
params.kmerseek_image = 'docker.io/olgabot/kmerseek@sha256:f7fc3df48e1cb434e41a8b67d5031c32e01c6f68435761937201bfb10371c7a2'
apptainer.runOptions = '--bind $SCRATCH'
process { withName: kmerseekIndex { errorStrategy = 'terminate'; maxRetries = 0 } }
EOF
export NXF_OPTS='-Xms512m -Xmx3g -XX:ActiveProcessorCount=2'
pids=()
for rank in order class subphylum; do
  (
    cd "$root/$rank"
    nextflow config "$workflow" -profile sherlock -c "$root/resources.config" -c "$root/kmer06.config" > resolved.config
    nextflow run "$workflow/main.nf" -profile sherlock -c "$root/resources.config" -c "$root/kmer06.config" -resume \
      --registry "$root/$rank/registry.json" --species "$(cat species.txt)" \
      --qfo_dir "$root" --swissprot_dat "$root/inputs/uniprot_sprot.dat.gz" \
      --reference_cache "$root/$rank/reference-taxonomy-20261201" --outdir "$root/$rank/results" \
      --taxon_manifest "$root/taxon_exclusions.json" \
      --run_tag "$rank" --with_kmerseek true --with_disorder false \
      --kmerseek_measured_dir "$root/measured" \
      --kmerseek_alphabets "$(cat "$code/design/scope_pairs.txt")" \
      --kmerseek_scaled 10 --kmerseek_extension extend --kmerseek_mismatch_penalty opt \
      --kmerseek_lowcomp false --pr_same_from region-length-scaled \
      --with_length_comparison false --max_forks 50 --queue_size 50 \
      --submit_rate_limit '5/1min'
  ) > "$root/$rank.driver.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
