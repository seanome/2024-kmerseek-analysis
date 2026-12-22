#!/usr/bin/env python3
"""Count the 20 standard amino acids in Swiss-Prot with seqkit, for Supplementary Fig. 1a.

tables/swissprot_2026_03_residue_counts.csv sets panel a's class widths and colours in
Supplementary Fig. 1; panel b's bits per letter and every k* in the older
figures/SuppFig1.pdf; and the bits in
tables/sf1_alphabet_entropy_seed_length.csv. This script remakes it from the UniProt
release FASTA with seqkit (one row per sequence, one column per residue), then sums the
columns. Letters other than the 20 (X, U, B, Z, O) are left out, as in the figure.

    python scripts/count_swissprot_residues.py \
        --fasta /Users/olga/data/uniprot/uniprot_sprot.2026_03.fasta.gz \
        --seqkit /Users/olga/anaconda3/envs/seqkit/bin/seqkit

With --check (the default) it stops if the counts differ from the committed table
instead of overwriting it; --write replaces the table.
"""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tables/swissprot_2026_03_residue_counts.csv"
STANDARD = "ACDEFGHIKLMNPQRSTVWY"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fasta", required=True, help="uniprot_sprot.2026_03.fasta.gz")
    ap.add_argument("--seqkit", default="seqkit")
    ap.add_argument("--write", action="store_true", help="replace the committed table")
    a = ap.parse_args()
    cmd = [a.seqkit, "fx2tab", "-n", "-i", "-l"]
    for r in STANDARD:
        cmd += ["-C", r]
    cmd.append(a.fasta)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"STOP: {' '.join(cmd)} failed ({r.returncode}):\n{r.stderr}")
    per_seq = pl.read_csv(
        io.StringIO(r.stdout),
        separator="\t",
        has_header=False,
        new_columns=["id", "length", *STANDARD],
    )
    counts = pl.DataFrame(
        {"residue": list(STANDARD), "count": [int(per_seq[c].sum()) for c in STANDARD]}
    )
    other = int(per_seq["length"].sum()) - int(counts["count"].sum())
    print(
        f"{per_seq.height:,} sequences, {int(per_seq['length'].sum()):,} letters, "
        f"{int(counts['count'].sum()):,} standard, {other:,} other letters left out"
    )
    if a.write:
        counts.write_csv(OUT)
        print(f"wrote {OUT}")
        return
    old = pl.read_csv(OUT)
    if not old.equals(counts):
        print(old.join(counts, on="residue", suffix="_seqkit"))
        raise SystemExit(f"STOP: seqkit counts differ from {OUT}")
    print(f"seqkit counts equal {OUT.name} for all 20 residues")


if __name__ == "__main__":
    main()
