#!/usr/bin/env bash
#SBATCH --job-name=deep-twilight-mmseqs2-pm2
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=normal,hns
#SBATCH --output=%x.%j.log
# Rerun only the MMseqs2 arm of the deep-twilight controls with --prefilter-mode 2, then score
# it with the same scoreTransfer command and inputs as job 45223635 (notebook 252).
#
# Why: in MMseqs2 18.8cc5c, --exhaustive-search 1 swaps query and target for a sequence search
# and still runs the k-mer prefilter (the 2026-09-25 search log says "Prefilter mode 0"). Only
# --prefilter-mode 2 aligns every family protein to every database protein (PR 258).
#
# Two scorings run here: "control" with the old mmseqs2.tsv, to check this job reproduces the
# notebook's outcomes.parquet, and "prefilter_mode2" with the new one.
#
# Sizing: the 2026-09-25 mmseqsSearch task took 1 min 25 s and 886 MB with 4 CPUs; PR 258's
# pilot aligned 3 M query-domain pairs with no prefilter in 3.3 s on 16 CPUs. This is 16 x 20,608
# = 330 k pairs of full-length proteins. scoreTransfer took 2 min and 49 MB. 30 min is ample.
#
# Run from nextflow-runs/deep-twilight-controls on Sherlock: sbatch rerun_mmseqs2_prefilter_mode2.sbatch
set -euo pipefail

D=$(pwd)
R=$D/run
OUT=$R/results-prefilter-mode2
OLD_MM=$R/work/81/dfeb6066224872482831e8bd817a79   # mmseqsSearch, 2026-09-25
OLD_ST=$R/work/74/164e0dafb3356443e46bdf32a14179   # scoreTransfer, job 45223635
MM_IMG=$SCRATCH/apptainer-cache/quay.io-biocontainers-mmseqs2@sha256-3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef.img
PY_IMG=$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-3e4f4d77f996ee97addbc235b68b3afd2f21130865e0eb2cba7abf7968a2d140.img
TMP=${L_SCRATCH_JOB:-$OUT/tmp}
binds=(-B "$SCRATCH" -B "$TMP")

mkdir -p "$OUT/mmseqs" "$TMP"
mm() { apptainer exec "${binds[@]}" "$MM_IMG" mmseqs "$@"; }
py() { apptainer exec "${binds[@]}" "$PY_IMG" bash -c "export PATH=$D/bin:\$PATH; $1"; }

# 1. Search, the main.nf mmseqsSearch command with --prefilter-mode 2
cd "$TMP"
cp "$OLD_MM/database.fasta" "$OLD_MM/deep_twilight_proteins.fasta" .
mm version > "$OUT/mmseqs/mmseqs_version.txt"
mm createdb database.fasta tdb > /dev/null
mm createdb deep_twilight_proteins.fasta qdb > /dev/null
/usr/bin/time -v apptainer exec "${binds[@]}" "$MM_IMG" mmseqs search qdb tdb aln tmp \
    -a -s 7.5 --prefilter-mode 2 -e 1000 --max-seqs 100000 --threads "$SLURM_CPUS_PER_TASK" \
    > "$OUT/mmseqs/mmseqs.log" 2> "$OUT/mmseqs/time.txt"
mm convertalis qdb tdb aln "$OUT/mmseqs/mmseqs.m8" \
    --format-output query,target,fident,qstart,qend,tstart,tend,evalue,bits,qaln,taln > /dev/null
grep -E "^Prefilter mode" "$OUT/mmseqs/mmseqs.log"

# 2. Normalise, as normalizeAlignments does
cd "$OUT/mmseqs"
py "normalize_alignments.py mmseqs2 mmseqs.m8 $OLD_MM/deep_twilight_proteins.fasta mmseqs2.tsv"

# 3. Score twice with the old scoreTransfer command: every input linked from its work directory
for run in control prefilter_mode2; do
    S=$OUT/score_$run
    mkdir -p "$S"
    cd "$S"
    find "$OLD_ST" -maxdepth 1 -type l -exec cp -P {} . \;
    if [[ $run == prefilter_mode2 ]]; then
        command rm -f mmseqs2.tsv
        cp "$OUT/mmseqs/mmseqs2.tsv" mmseqs2.tsv
    fi
    cp "$OLD_ST/.command.sh" score.command.sh
    py "bash -ue score.command.sh"
    sha256sum outcomes.parquet calls.parquet pair_kmers.parquet mmseqs2.tsv
done

[[ ${L_SCRATCH_JOB:-} ]] || command rm -rf "$OUT/tmp"
