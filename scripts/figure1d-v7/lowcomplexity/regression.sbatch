#!/bin/bash
# Figure 1d regression cases on the kmerseek 0.6.0 release image: notebook 344's three
# dipeptide decoys (DSPP decoy against TBC1D10B, elastin decoy against FMN2, and the
# A0A0G2JKW9 decoy against SRSF11) searched against the human proteome notebook 344 used
# (QfO 2020_04 UP000005640, 20,600 proteins), hp_lehninger2 k = 19, scaled 1, under the
# four Pr(same) rules, with --max-evalue inf. Three search kinds per rule:
#   fixedK  extended (penalty 2, give-up margin 8), K 0.0008 and r_database 0.738, the fit
#           notebook 344 made, which kmerseek's own tests use for these regions;
#   ownfit  extended, with the Karlin-Altschul fit the rule's own index stored;
#   exact   no extension (penalty 0), the setting of kmerseek's elastin x FMN2 pin.
# Submit from the clone's top folder (needs setup.sbatch done):
#   sbatch scripts/figure1d-v7/lowcomplexity/regression.sbatch
# Size: notebook 344's index of this proteome at k = 19 took 2 min 32 s and 3 GB
# (data/344_region_evalue_calibration_run trace); four indexes plus 12 searches of 3
# queries fit well inside the ask.
#SBATCH --job-name=fig1d-lc-regression
#SBATCH --partition=hns,normal
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/scratch/users/olgabot/fig1d-v7-lowcomplexity/logs/%x.%j.out
set -euo pipefail

repo=$SLURM_SUBMIT_DIR
env=$GROUP_HOME/olgabot/envs/fig1d-lowcomplexity
img=$SCRATCH/apptainer-cache/docker.io-olgabot-kmerseek@sha256-9f804041d62c3b5663b6b7fcb6b2ed62d21c0c18a53c1f186466028f9aecb8d6.img
human=$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo/Eukaryota/UP000005640_9606.fasta
nb344=$SCRATCH/2024-kmerseek-analysis-nb344/nextflow-runs/region-evalue-calibration/run/results/decoys
out=$SCRATCH/fig1d-v7-lowcomplexity/regression
mkdir -p "$out"
cd "$out"
ks() { apptainer exec --bind "$SCRATCH" "$img" kmerseek "$@"; }

echo "74bf5689099474ca85a96b090c722ece  $human" | md5sum -c -
ks --version | tee versions.txt
apptainer exec "$img" cat /etc/kmerseek_git_sha >> versions.txt 2>/dev/null || echo "no /etc/kmerseek_git_sha" >> versions.txt
sha256sum "$img" >> versions.txt

# The three decoys, taken from notebook 344's own decoy files.
cat "$nb344"/dipeptide.chunk_*.fasta \
  | "$env/bin/seqkit" grep -r -p '^(Q9NZW4__dipeptide_r2|P15502__dipeptide_r2|A0A0G2JKW9__dipeptide_r4)$' \
  > decoys.fa
grep -c '>' decoys.fa | grep -qx 3
# Files, not <(...): set -e cannot see a failure inside a process substitution, nor a failed cmp
# on the left of &&. Either now stops the job before any search runs.
"$env/bin/seqkit" fx2tab -i decoys.fa | sort > decoys.fresh.tsv
"$env/bin/seqkit" fx2tab -i "$repo/data/figure1d-v7/lowcomplexity/regression/decoys.fa" | sort > decoys.committed.tsv
cmp decoys.fresh.tsv decoys.committed.tsv || { echo "decoys differ from the committed copy" >&2; exit 1; }
echo "decoys equal the committed copy" | tee -a versions.txt

for rule in pair region region-scaled region-length-scaled; do
  db=human.hp_lehninger2.k19.$rule.db
  if [ ! -e "$db.done" ]; then
    command rm -rf "$db"
    ks index --input "$human" --output "$db" --alphabet hp_lehninger2 --ksize 19 --scaled 1 \
      --extend-mismatch-penalty 2 --extend-xdrop 8 --pr-same-from "$rule" \
      --ka-survival-out "ka_survival.$rule.csv" 2> "index.$rule.log"
    touch "$db.done"
  fi
  common=(--query decoys.fa --target "$db" --alphabet hp_lehninger2 --ksize 19
          --pr-same-from "$rule" --max-evalue inf --ka-queries 0)
  ks search "${common[@]}" --extend-mismatch-penalty 2 --extend-xdrop 8 \
    --ka-k 0.0008 --ka-r-database 0.738 --output "regions.fixedK.$rule.csv" 2> "search.fixedK.$rule.log"
  ks search "${common[@]}" --extend-mismatch-penalty 2 --extend-xdrop 8 \
    --output "regions.ownfit.$rule.csv" 2> "search.ownfit.$rule.log"
  ks search "${common[@]}" --extend-mismatch-penalty 0 \
    --output "regions.exact.$rule.csv" 2> "search.exact.$rule.log"
done
wc -l regions.*.csv

cd "$repo/scripts/figure1d-v7/lowcomplexity"
"$env/bin/python" regression_table.py --search-dir "$out" --decoys "$out/decoys.fa" --database "$human" \
  --out-dir "$out/tables"
