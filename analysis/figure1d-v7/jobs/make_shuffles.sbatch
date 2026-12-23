#!/bin/bash
# Dipeptide shuffles of all 15,177 SCOPe40 domains with seeds 1, 2 and 3, made exactly as the
# seed-1 FASTA of the RC1 shuffled run was: same script (md5 85480ec8...), same input, same
# flags, same Python (the RC1 -py image). Seed 1 is remade only to prove the recipe: its md5
# must equal the existing file's (5ba8247d...). Then subsets to the 5,713 queries and checks.
#SBATCH --job-name=fig1d-shuffles
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x.%j.out
set -euo pipefail
CODE=$PWD
SRC="$SCRATCH/2024-kmerseek-analysis-k06-scope40/nextflow-runs/scope40-alphabet-ksize-v040"
SHUF_PY="$SRC/../scope40-lowcomplexity-null/bin/shuffle_fasta.py"
IDS="$SRC/runs/v060-figure-controls-shuffled/work/20/efde9ff5cc7e22b9537f5347aef30d/scope40.ids.fa"
OLD1="$SRC/runs/v060-figure-controls-shuffled/work/7f/569e863271c2e2638af224a5ee73fe/scope40.shuffled_k2_seed1.fa"
IMG="$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek-0.6.0-rc1-py.img"
IN="$SCRATCH/scope/results-scope40-v060-release-fig1d/inputs"
mkdir -p "$IN/shuffles"; cd "$IN/shuffles"
ml purge; ml python/3.12.1
PY="$SCRATCH/venvs/nb275/bin/python"
for seed in 1 2 3; do
  cmd=(python3 "$SHUF_PY" --input "$IDS" --output scope40.shuffled_k2_seed$seed.fa --seed $seed --shuffle-k 2 --report scope40.shuffled_k2_seed$seed.report.tsv)
  echo "apptainer exec $IMG ${cmd[*]}" >> commands.txt
  apptainer exec "$IMG" "${cmd[@]}"
done
md5sum "$SHUF_PY" "$IDS" "$OLD1" scope40.shuffled_k2_seed*.fa > md5.txt
cat md5.txt
[ "$(md5sum < "$OLD1")" = "$(md5sum < scope40.shuffled_k2_seed1.fa)" ] || { echo "seed 1 not reproduced" >&2; exit 1; }
for seed in 2 3; do
  "$PY" "$CODE/bin/subset_fasta.py" --fasta scope40.shuffled_k2_seed$seed.fa --ids "$CODE/queries_5713.txt" --out queries.shuffled_seed$seed.fa
  cd "$CODE/bin" && "$PY" check_shuffle.py --real "$IDS" --shuffled "$IN/shuffles/scope40.shuffled_k2_seed$seed.fa" \
      --queries "$CODE/queries_5713.txt" --out-tsv "$IN/shuffle_seed${seed}_check.tsv" --out-json "$IN/shuffle_seed${seed}_check.json"
  cd "$IN/shuffles"
  # run_searches.sbatch reads any file with this name, so it gets it only after the check.
  mv -f queries.shuffled_seed$seed.fa "$IN/"
done
# Do two seeds give the same shuffle for any query?
"$PY" -c "
import sys; sys.path.insert(0, '$CODE/bin')
from subset_fasta import records
q = set(open('$CODE/queries_5713.txt').read().split())
s = {k: dict(r for r in records('scope40.shuffled_k2_seed%d.fa' % k) if r[0] in q) for k in (1, 2, 3)}
same = {f'{a}-{b}': sum(s[a][x].upper() == s[b][x].upper() for x in q) for a, b in ((1, 2), (1, 3), (2, 3))}
print('queries with identical shuffles between seeds:', same)
open('$IN/shuffle_seed_overlap.txt', 'w').write(str(same) + '\n')
"
