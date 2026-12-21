#!/bin/bash
# Build the kmer_occupancy counter in this clone with Sherlock's Rust module, then run its
# tests. Usage, from the repository root: sbatch tools/kmer_occupancy/sherlock/build.sbatch
set -euo pipefail
module load rust/1.90.0
cd "${SLURM_SUBMIT_DIR:-.}/tools/kmer_occupancy"
rustc --version
cargo build --release --locked
cargo test --release --locked
./target/release/kmer_occupancy --version
