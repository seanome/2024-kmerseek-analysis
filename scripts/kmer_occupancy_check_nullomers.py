"""Count the missing k-mers of a database a second way, with numpy, and compare.

For every alphabet this takes the first k at which the merged tables have a nullomer (a
possible k-mer that never appears in the database), counts the windows and the nullomers at
that k without the Rust counter, and writes one row per alphabet: both counts, whether they
equal the tables, and the first 20 nullomers. The report quotes the result.

Example, on the two files the committed Human and Swiss-Prot counts were made from:
    python scripts/kmer_occupancy_check_nullomers.py \
        --fasta human=~/data/uniprot/2026_04/UP000005640_9606.fasta.gz \
        swissprot=~/data/uniprot/2026_04/uniprot_sprot.fasta.gz
"""

import argparse
import gzip
import hashlib
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import DEFAULT_ALPHABETS, read_alphabets, read_tsv  # noqa: E402

COLUMNS = [
    "database",
    "fasta_sha256",
    "alphabet",
    "k",
    "n_windows",
    "n_nullomers",
    "same_as_tables",
    "first_nullomers",
]
SKIP = (
    255  # marks a residue that is not one of the 20, and the gap between two proteins
)
CHUNK = 8 << 20


def read_residues(path):
    """Every residue as one array, with '>' between proteins."""
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    records = (b"\n" + data.replace(b"\r", b"")).split(b"\n>")[1:]
    seqs = [r.partition(b"\n")[2].replace(b"\n", b"") for r in records]
    return np.frombuffer(b">".join(seqs) + b">", dtype=np.uint8), sha256


def count(residues, groups, k):
    """n_windows, and the sorted numbers of the k-mers that never appear."""
    letter = np.full(256, SKIP, np.uint8)
    for i, group in enumerate(groups):
        for aa in group:
            letter[ord(aa)] = letter[ord(aa.lower())] = i
    seen = np.zeros(len(groups) ** k, bool)
    n_windows = 0
    for start in range(0, len(residues), CHUNK):
        x = letter[residues[start : start + CHUNK + k - 1]]
        n = len(x) - k + 1
        if n <= 0:
            continue
        skipped = np.concatenate([[0], np.cumsum(x == SKIP)])
        ok = skipped[k:] == skipped[:-k]
        number = np.zeros(n, np.int64)
        for i in range(k):
            number = number * len(groups) + x[i : i + n]
        seen[number[ok]] = True
        n_windows += int(ok.sum())
    return n_windows, np.flatnonzero(~seen)


def spell(number, groups, k):
    """A k-mer, each letter written as the first amino acid of its group."""
    out = []
    for _ in range(k):
        number, i = divmod(int(number), len(groups))
        out.append(groups[i][0])
    return "".join(reversed(out))


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--fasta", nargs="+", required=True, metavar="DATABASE=FASTA")
    p.add_argument("--results", type=Path, default=REPO / "results/kmer_occupancy")
    p.add_argument("--alphabets-file", type=Path, default=DEFAULT_ALPHABETS)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    tables = {
        (r["database"], r["alphabet"], r["k"]): r
        for r in read_tsv(args.results / "kmer_occupancy.tsv")
    }
    first = {
        (r["database"], r["alphabet"]): r["k_first_nullomer"]
        for r in read_tsv(args.results / "kmer_occupancy_summary.tsv")
    }
    alphabets = read_alphabets(args.alphabets_file)
    rows = []
    for item in args.fasta:
        db, _, path = item.partition("=")
        if not any(d == db for d, _ in first):
            sys.exit(f"{db!r} is not in the tables; write DATABASE=FASTA")
        residues, sha256 = read_residues(Path(path).expanduser())

        def check(alphabet):
            name, _n, classes = alphabet
            groups, k = classes.split(), first[db, name]
            if k == "NA":  # counting stopped before a k-mer was missing
                return None
            n_windows, missing = count(residues, groups, int(k))
            want = tables[db, name, k]
            same = (n_windows, len(missing)) == (
                int(want["n_windows"]),
                int(want["n_nullomers"]),
            )
            words = " ".join(spell(m, groups, int(k)) for m in missing[:20])
            return [
                db,
                sha256,
                name,
                k,
                n_windows,
                len(missing),
                "yes" if same else "NO",
                words,
            ]

        with ThreadPool(args.threads) as pool:
            rows += [r for r in pool.map(check, alphabets, chunksize=1) if r]
    out = args.results / "nullomers_numpy_check.tsv"
    lines = ["\t".join(map(str, r)) for r in [COLUMNS, *rows]]
    out.write_text("\n".join(lines) + "\n")
    differ = [f"{r[0]} {r[2]}" for r in rows if r[6] != "yes"]
    print(f"{len(rows) - len(differ)} of {len(rows)} equal the tables; wrote {out}")
    if differ:
        print("differ: " + ", ".join(differ), file=sys.stderr)
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
