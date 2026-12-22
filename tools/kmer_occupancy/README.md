# kmer_occupancy

Exact counts of how many of the `a^k` possible k-mers of a reduced amino-acid alphabet appear
in a protein database (occupancy), and how many never appear (nullomers). One presence bitmap
per k, no hashing or sampling. Windows with a non-standard residue (B, J, O, U, X, Z, `*`, ...)
are skipped and never cross two proteins.

```bash
cargo build --release --locked
cargo test --release
./target/release/kmer_occupancy windows --fasta db.fasta.gz --out windows.tsv
./target/release/kmer_occupancy count --fasta db.fasta.gz --alphabet-name hp_lehninger2 \
    --classes "AFGILMPVWY CDEHKNQRST" --windows windows.tsv --out count.tsv
./target/release/kmer_occupancy expected --shares "0.53 0.47" --k 20 --n-windows 209008777
```

- Driver for one database, all 24 alphabets (`alphabets_24.tsv`): `scripts/kmer_occupancy_run.py`
- Tables and checks: `scripts/kmer_occupancy_merge.py`; figures: `scripts/kmer_occupancy_figures.py`;
  report and captions: `scripts/kmer_occupancy_report.py`
- UniRef on Sherlock: `scripts/kmer_occupancy_sherlock.py plan|submit` with the jobs in `sherlock/`
- Results: `results/kmer_occupancy/REPORT.md`

The Sherlock jobs write to `~/kmer_occupancy/`, and the report reads only this repository. To
bring new UniRef counts back, from the repository root on the laptop:

```bash
rsync -av --exclude '*.partial' 'dtn.sherlock.stanford.edu:~/kmer_occupancy/raw/uniref*' results/kmer_occupancy/raw/
python scripts/kmer_occupancy_merge.py
python scripts/kmer_occupancy_figures.py
python scripts/kmer_occupancy_report.py
```
