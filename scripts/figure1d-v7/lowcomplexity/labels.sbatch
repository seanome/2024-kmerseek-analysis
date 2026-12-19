#!/bin/bash
# Figure 1d: low-complexity labels for the 15,177 SCOPe40 domains and their seed-1
# dipeptide shuffles, made before any Figure 1d score is read.
#   segmasker (BLAST+ 2.16.0 module), window 12, locut 2.2, hicut 2.5, on the 20-letter
#   sequences (upper-cased first), and per-alphabet entropy, dominant-class share and
#   longest one-class run (sequence_complexity.py).
# Submit from the clone's top folder (needs setup.sbatch done):
#   sbatch scripts/figure1d-v7/lowcomplexity/labels.sbatch
#SBATCH --job-name=fig1d-lc-labels
#SBATCH --partition=hns,normal
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=/scratch/users/olgabot/fig1d-v7-lowcomplexity/logs/%x.%j.out
set -euo pipefail

repo=$SLURM_SUBMIT_DIR
env=$GROUP_HOME/olgabot/envs/fig1d-lowcomplexity
src=$SCRATCH/scope/results-scope40-alphabet-ksize-v060-figure-shuffled-k2-seed1
out=$SCRATCH/fig1d-v7-lowcomplexity/labels
mkdir -p "$out"
cd "$out"

ml purge
ml biology ncbi-blast+/2.16.0
segmasker -version | tee versions.txt
"$env/bin/seqkit" version | tee -a versions.txt
(cd "$repo" && git rev-parse HEAD) | sed 's/^/analysis repo /' | tee -a versions.txt

# Inputs and their checksums (inventory-scope40-v060.md: shuffled md5 5ba8247d...).
md5sum "$src/scope40.ids.fa" "$src/scope40.shuffled_k2_seed1.fa" \
  "$SCRATCH/scope/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa" | tee inputs.md5
# scope40.ids.fa must hold the ASTRAL sequences unchanged (ids shortened only).
"$env/bin/seqkit" fx2tab -n -i "$SCRATCH/scope/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa" \
  | sort > astral.tsv
for kind in real shuffled; do
  if [ $kind = real ]; then fa=$src/scope40.ids.fa; else fa=$src/scope40.shuffled_k2_seed1.fa; fi
  "$env/bin/seqkit" seq -u "$fa" > $kind.upper.fa
  "$env/bin/seqkit" fx2tab -n -i $kind.upper.fa > $kind.tsv
  segmasker -in $kind.upper.fa -window 12 -locut 2.2 -hicut 2.5 -outfmt interval -out $kind.seg.txt
done
if "$env/bin/seqkit" fx2tab -n -i "$src/scope40.ids.fa" | sort | cmp -s - astral.tsv; then
  echo "scope40.ids.fa sequences equal ASTRAL 2.08 40%" | tee -a versions.txt
else
  echo "WARNING: scope40.ids.fa sequences differ from ASTRAL 2.08 40%" | tee -a versions.txt
fi

cd "$repo/scripts/figure1d-v7/lowcomplexity"
"$env/bin/python" sequence_complexity.py \
  --real "$out/real.tsv" --real-seg "$out/real.seg.txt" \
  --shuffled "$out/shuffled.tsv" --shuffled-seg "$out/shuffled.seg.txt" \
  --manifest "$repo/docs/figure1d-v7/settings_manifest.json" --out-dir "$out"
command rm -f "$out"/real.upper.fa "$out"/shuffled.upper.fa "$out"/astral.tsv
ls -la "$out"
