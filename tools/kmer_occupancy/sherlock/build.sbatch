#!/bin/bash
# Build the kmer_occupancy counter in this clone with Sherlock's Rust module, then run its
# tests. Usage, from the repository root: sbatch tools/kmer_occupancy/sherlock/build.sbatch [folder]
# With a folder, the tested program is also copied there as kmer_occupancy.<job id>.
set -euo pipefail
module load rust/1.90.0
cd "${SLURM_SUBMIT_DIR:-.}/tools/kmer_occupancy"
rustc --version
cargo build --release --locked
cargo test --release --locked
./target/release/kmer_occupancy --version
if [ -n "${1:-}" ]; then
  mkdir -p "$1"
  /bin/cp -f target/release/kmer_occupancy "$1/kmer_occupancy.${SLURM_JOB_ID:?}"
fi
