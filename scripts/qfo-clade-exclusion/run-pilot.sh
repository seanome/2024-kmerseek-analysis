#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run in a Slurm allocation}" "${SCRATCH:?}"
code=${1:?source directory}
data=${2:?input directory}
launch=${3:?new launch directory}
module load devel python/3.12.1 biology hmmer/3.4 nextflow/25.04.7
mkdir -p "$data"
if [ ! -f "$data/Pfam-A.seed.gz" ]; then
    curl -fL --retry 3 --speed-limit 1024 --speed-time 60 https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam38.2/Pfam-A.seed.gz -o "$data/Pfam-A.seed.gz.part"
    mv "$data/Pfam-A.seed.gz.part" "$data/Pfam-A.seed.gz"
fi
printf '7a37e1237d5d20c35b236c9f5a9ac797  %s/Pfam-A.seed.gz\n' "$data" | md5sum -c -
if [ ! -f "$data/taxonomy.zip" ]; then
    curl -fL --retry 3 --speed-limit 1024 --speed-time 60 https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump_archive/taxdmp_2026-12-01.zip -o "$data/taxonomy.zip.part"
    mv "$data/taxonomy.zip.part" "$data/taxonomy.zip"
fi
printf '1efbd2880906ec84aa120f803b381be4dbd310ffffaa6935c63f9d4e80df5d53  %s/taxonomy.zip\n' "$data" | sha256sum -c -
unzip -oq "$data/taxonomy.zip" nodes.dmp merged.dmp -d "$data"
mkdir -p "$launch"
cd "$launch"
export NXF_OPTS='-Xms512m -Xmx2g -XX:ActiveProcessorCount=4'
export OMP_NUM_THREADS=2
nextflow run "$code/main.nf" -resume \
 --seed "$data/Pfam-A.seed.gz" --nodes "$data/nodes.dmp" --merged "$data/merged.dmp" \
 --manifest "$code/design/exclusions.tsv" \
 --qfo_dir "$SCRATCH/2024-kmerseek-analysis/nextflow-runs/qfo-pfam-region-benchmark/data/qfo" \
 --outdir "$launch/results" --labels mouse,fly,ecoli --family_limit 100 --query_limit 1000
