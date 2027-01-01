#!/bin/bash
# Build the kmerseek binary of kmerseek PR 173 (fitted run E-value) on Sherlock, for
# pilot_run_fitted/search.sbatch. Clone and check out the commit first, on the login node:
#   git clone https://github.com/seanome/kmerseek.git $SCRATCH/kmerseek-run-evalue-fit
#   cd $SCRATCH/kmerseek-run-evalue-fit && git fetch origin olgabot/run-evalue-fit && git checkout FETCH_HEAD
#   sbatch --chdir=$SCRATCH/kmerseek-run-evalue-fit <this file>
# Modules as in kmerseek's scripts/profile_chance_minimum.sbatch, which built on Sherlock.
#SBATCH --job-name=build-kmerseek-run-fitted
#SBATCH --account=ayeletv
#SBATCH --partition=hns,normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=build_%j.log
set -euo pipefail
# python/3.12.1 is loaded for its libtinfo.so.6, which llvm's libclang needs.
module load python/3.12.1 rust/1.90.0 llvm/17.0.6 cmake/3.31.4 gcc/14.2.0
LLVM_ROOT=/share/software/user/open/llvm/17.0.6
CPATH=$(printf '%s' "${CPATH:-}" | tr ':' '\n' | { grep -v "^$LLVM_ROOT" || true; } | paste -sd: -)
export CPATH LIBCLANG_PATH=$LLVM_ROOT/lib CC=gcc CXX=g++ CARGO_HOME=$SCRATCH/.cargo
git log --oneline -1
cargo build --release --bin kmerseek
./target/release/kmerseek --version || true
