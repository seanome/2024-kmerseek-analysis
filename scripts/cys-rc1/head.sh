#!/bin/bash
set -euo pipefail
repo=$1
launch=$2
mode=$3
cd "$launch"
if [ "${NF_IN_TMUX:-0}" != 1 ]; then
 socket="/tmp/cys-rc1-${SLURM_JOB_ID:?}"
 printf -v command 'env NF_IN_TMUX=1 NF_SOCKET=%q bash %q %q %q %q' "$socket" "$repo/scripts/cys-rc1/head.sh" "$repo" "$launch" "$mode"
 tmux -S "$socket" new-session -d -s nextflow "$command"
 trap 'tmux -S "$socket" send-keys -t nextflow C-c 2>/dev/null || true' TERM
 tmux -S "$socket" wait-for finished
 exit "$(cat workflow.exitcode)"
fi
trap 'status=$?; printf "%s\n" "$status" > workflow.exitcode; tmux -S "$NF_SOCKET" wait-for -S finished' EXIT
exec > >(tee -a "$launch/workflow.log") 2>&1
module load biology nextflow/25.04.7
image="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
sha256sum "$image" > image.sha256
apptainer exec "$image" kmerseek --version > kmerseek.version.txt
# This is the same cached RC1 image as the approved QFO pilot, not the final release.
grep -q '0.6.0' kmerseek.version.txt
if [ "$mode" = alphabet-full ]; then
 apptainer exec "$image" cat /etc/kmerseek_git_sha > kmerseek.source.txt
 grep -qx '7fc717401f1b08f7454641ded436677ac0b9efb8' kmerseek.source.txt
 apptainer exec "$image" kmerseek index --help > index.help.txt
 python3 - "$launch/settings.csv" index.help.txt <<'PYHELP'
import csv, sys
names = {r['alphabet'] for r in csv.DictReader(open(sys.argv[1]))}
help_text = open(sys.argv[2]).read()
missing = sorted(a for a in names if a not in help_text)
if missing:
    raise SystemExit('Alphabets missing from RC1: ' + ', '.join(missing))
PYHELP
fi
export NXF_OPTS='-Xms512m -Xmx6g'
# Positional arguments allow zero optional flags under Bash 4.2 with set -u.
set --
if [ "$mode" = cys2-pilot ]; then
 set -- --only Cnidaria --sample_non_toxins 20000 --queries_per_framework 10
fi
if [ "${NF_RESUME:-0}" = 1 ]; then
 set -- "$@" -resume
fi
"${NF:-/share/software/user/open/nextflow/25.04.7/bin/nextflow}" run "$repo/nextflow-runs/cys-frameworks/main.nf" -profile sherlock -c "$launch/restart.config" --settings "$launch/settings.csv" --kmerseek_image "$image" --pr_same_from region-length-scaled --swissprot_fasta "$SCRATCH/data/cys-frameworks/uniprot_sprot.fasta.gz" --reference_entries "$SCRATCH/data/cys-frameworks/reference_entries.csv" --level phylum --outdir "$launch/results" "$@"
if [ "$mode" = cys2-pilot ]; then
 python3 "$repo/scripts/cys-rc1/check-pilot.py" "$launch/results/kmerseek"
fi
