#!/bin/bash
# Queries for the whole-proteome test of the run E-value (kmerseek PR 173): N proteins drawn
# from one proteome with a fixed seed, each shuffled on its own keeping its dipeptide counts
# (the same shuffle as the SCOPe40 pilot), so every hit against a real proteome is chance.
#   sbatch --export=ALL,HERE=<this folder>,PROTEOME=<fasta>,OUT_FA=<shuffled fasta> <this file>
#SBATCH --job-name=proteome-shuffled-queries
#SBATCH --account=ayeletv
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/proteome-shuffled-queries.%j.log
set -euo pipefail
ml python/3.12.1
HERE=${HERE:?folder of this script}
PROTEOME=${PROTEOME:?proteome FASTA}
OUT_FA=${OUT_FA:?shuffled query FASTA to write}
N=${N:-2000}
SEED=${SEED:-1}
PY=${PY:-$SCRATCH/venvs/nb275/bin/python}
sample=${OUT_FA%.fa}.unshuffled.fa
"$PY" - "$PROTEOME" "$sample" "$N" "$SEED" <<'PYEOF'
import random
import sys

path, out, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
records, header, lines = [], None, []
for line in open(path):
    if line.startswith(">"):
        if header is not None:
            records.append((header, "".join(lines)))
        # first word only: a UniProt description can hold a comma, which breaks the CSV
        header, lines = line.split()[0], []
    else:
        lines.append(line.strip())
records.append((header, "".join(lines)))
picked = sorted(random.Random(seed).sample(range(len(records)), n))
with open(out, "w") as handle:
    for i in picked:
        handle.write(f"{records[i][0]}\n{records[i][1]}\n")
print(f"{len(records)} proteins, {n} drawn, {sum(len(records[i][1]) for i in picked)} residues")
PYEOF
"$PY" "$HERE/../../scope40-lowcomplexity-null/bin/shuffle_fasta.py" --input "$sample" --output "$OUT_FA" --seed "$SEED" --shuffle-k 2
grep -c '>' "$sample" "$OUT_FA"
