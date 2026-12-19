#!/usr/bin/env bash
# One MMseqs2 all-against-all search of the SCOPe40 domains (SCOPe 2.08, 15,177 domains).
# Usage: run_mmseqs.sh <setting> <query_db> <target_db> <outdir>
#   foldseek_published  the command in Foldseek's benchmark (steineggerlab/foldseek-analysis,
#                       scopbenchmark/scripts/runMMseqs.sh): prefilter on
#   no_prefilter        the same with the prefilter turned off (--prefilter-mode 2): every query
#                       is aligned to every target
#   exhaustive_search   the same with --exhaustive-search 1 instead. For a sequence search this
#                       does NOT turn the prefilter off: MMseqs2 18 swaps query and target and
#                       still prefilters, at --max-seqs 300 (search log, pilot of 2026-12-19)
#   aws_easy_search     the command of nextflow-runs/scope40-benchmark-aws (mmseqs easy-search
#                       -s 7.5 -e 10, default --max-seqs 300); its July 2026 output was not kept
set -euo pipefail
setting=$1; qdb=$2; tdb=$3; out=$4
img=${MMSEQS_IMG:-$SCRATCH/apptainer-cache/quay.io-biocontainers-mmseqs2@sha256-3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef.img}
binds=(-B "$SCRATCH")
[[ -n ${L_SCRATCH_JOB:-} ]] && binds+=(-B "$L_SCRATCH_JOB")   # node-local temp space
mm() { apptainer exec "${binds[@]}" "$img" mmseqs "$@"; }
threads=(--threads "${SLURM_CPUS_PER_TASK:-4}")
case $setting in
  foldseek_published) common=(-a -s 7.5 -e 10000); extra=(--max-seqs 2000) ;;
  no_prefilter)       common=(-a -s 7.5 -e 10000); extra=(--prefilter-mode 2) ;;
  exhaustive_search)  common=(-a -s 7.5 -e 10000); extra=(--exhaustive-search 1) ;;
  aws_easy_search)    common=(-s 7.5 -e 10);      extra=(--max-seqs 300) ;;  # 300 is the default
  *) echo "unknown setting $setting" >&2; exit 2 ;;
esac
tmp=${L_SCRATCH_JOB:-$out/tmp_$setting}/mm_$setting
mkdir -p "$out" "$tmp"
mm version > "$out/$setting.mmseqs_version.txt"
echo "mmseqs search $qdb $tdb result tmp ${common[*]} ${extra[*]}" > "$out/$setting.command.txt"
/usr/bin/time -v apptainer exec "${binds[@]}" "$img" mmseqs search "$qdb" "$tdb" "$tmp/result" "$tmp/t" "${common[@]}" "${extra[@]}" "${threads[@]}" \
  > "$out/$setting.search.log" 2> "$out/$setting.time.txt"
mm convertalis "$qdb" "$tdb" "$tmp/result" "$tmp/out.tsv" --threads "${SLURM_CPUS_PER_TASK:-4}" \
  --format-output "query,target,bits,evalue" > /dev/null
gzip -c "$tmp/out.tsv" > "$out/$setting.hits.tsv.gz"
rm -rf "$tmp"
