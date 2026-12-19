#!/bin/bash
# Run inside a compute allocation before submitting the full alphabet run.
set -euo pipefail
: "${SLURM_JOB_ID:?Validation requires a compute allocation}"
repo=$1
launch=$2
image="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
module load biology nextflow/25.04.7
apptainer exec "$image" cat /etc/kmerseek_git_sha > "$launch/kmerseek.source.txt"
grep -qx '7fc717401f1b08f7454641ded436677ac0b9efb8' "$launch/kmerseek.source.txt"
apptainer exec "$image" kmerseek index --help > "$launch/index.help.txt"
python3 - "$launch" <<'PY'
import csv, pathlib, sys
root = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader((root/'settings.csv').open()))
help_text = (root/'index.help.txt').read_text()
assert len(rows) == 168 and len({(r['alphabet'],r['ksize']) for r in rows}) == 168
assert all(r['alphabet'] in help_text for r in rows)
PY
mkdir "$launch/stub-validation"
cd "$launch/stub-validation"
cat > stub.config <<'CONFIG'
params.alphabet_batches = true
process {
    executor = 'local'
    withName: '.*' { cpus = 1; memory = 64.MB; time = 5.min; maxForks = 2; container = null }
}
executor.cpus = 1
apptainer.enabled = false
CONFIG
export NXF_OPTS='-Xms128m -Xmx1g'
/share/software/user/open/nextflow/25.04.7/bin/nextflow run "$repo/nextflow-runs/cys-frameworks/main.nf" -profile standard -c stub.config -stub-run --alphabet_batches true --settings "$launch/settings.csv" --swissprot_fasta "$SCRATCH/data/cys-frameworks/uniprot_sprot.fasta.gz" --reference_entries "$SCRATCH/data/cys-frameworks/reference_entries.csv" --outdir "$PWD/results"
python3 - "$launch/settings.csv" results/kmerseek <<'PY'
import csv, pathlib, sys
rows = list(csv.DictReader(open(sys.argv[1])))
expected = {'phylum.%s.%s.k%s.hits.csv' % (c,r['alphabet'],r['ksize']) for c in ('Arthropoda','Cnidaria','Mollusca') for r in rows}
actual = {p.name for p in pathlib.Path(sys.argv[2]).glob('*.hits.csv')}
assert actual == expected, (len(actual),len(expected), sorted(expected-actual)[:5])
print('All 504 full-run output filenames verified with Nextflow stubs')
PY
