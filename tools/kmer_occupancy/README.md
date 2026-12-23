# kmer_occupancy

Exact counts of how many of the `a^k` possible k-mers of a reduced amino-acid alphabet appear
in a protein database (occupancy), and how many never appear (nullomers). One presence bitmap
per k, no hashing or sampling. Windows with a non-standard residue (B, J, O, U, X, Z, `*`, ...)
are skipped and never cross two proteins.

```bash
cd tools/kmer_occupancy
cargo build --release --locked
cargo test --release
./target/release/kmer_occupancy windows --fasta db.fasta.gz --out windows.tsv
./target/release/kmer_occupancy count --fasta db.fasta.gz --alphabet-name hp_lehninger2 \
    --classes "AFGILMPVWY CDEHKNQRST" --windows windows.tsv --out count.tsv
./target/release/kmer_occupancy expected --shares "0.53 0.47" --k 20 --n-windows 198037169
```

The last line is the random-letters model for Swiss-Prot at k = 20: the share of residues in each
of the two letters, and n_windows at that same k, which is in `windows.tsv`.

If a change to the counter can alter a count, raise `COUNTING_VERSION` in `src/lib.rs`. The
driver then makes `windows.tsv` and the counts again, and the merge refuses counts made under the old rules.

- Driver for one database, all 24 alphabets (`alphabets_24.tsv`): `scripts/kmer_occupancy_run.py`
- Tables and checks: `scripts/kmer_occupancy_merge.py`; figures: `scripts/kmer_occupancy_figures.py`;
  report and captions: `scripts/kmer_occupancy_report.py`
- UniRef on Sherlock: `scripts/kmer_occupancy_sherlock.py plan|submit` with the jobs in `sherlock/`
- Results: `results/kmer_occupancy/REPORT.md`

The Sherlock jobs write to `~/kmer_occupancy/`, and the report reads only this repository. To
bring new UniRef counts back, wait until the `occ-merge` job has finished, then run this from the
repository root on the laptop. It is one command: a step that fails stops the ones after it.
`--delete` removes files from the copied `uniref*` folders that Sherlock does not have, so old and
new counts are never mixed. `sherlock-dtn` is an alias in `~/.ssh/config`.

The three UniRef folders counted on Sherlock in December 2026 have no `alphabets.tsv`, the record of
the residue groups. Without it `submit` stops, and so does the merge after this copy. Before either,
run this once on Sherlock, from the repository root:

```bash
for level in uniref50 uniref90 uniref100; do /bin/cp tools/kmer_occupancy/alphabets_24.tsv ~/kmer_occupancy/raw/$level/alphabets.tsv; done
```

Then copy the counts back:

```bash
cargo build --release --locked --manifest-path tools/kmer_occupancy/Cargo.toml &&
pixi exec rsync -av --delete --exclude '*.partial' 'sherlock-dtn:/home/users/olgabot/kmer_occupancy/raw/uniref*' results/kmer_occupancy/raw/ &&
python scripts/kmer_occupancy_merge.py &&
python scripts/kmer_occupancy_figures.py &&
python scripts/shrink_png.py figures/kmer_occupancy_*.png &&
python scripts/kmer_occupancy_report.py
```
