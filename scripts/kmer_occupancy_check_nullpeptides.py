"""Count the missing k-mers of a database a second way, with numpy, and compare.

For every alphabet this takes the first k at which the merged tables have a nullpeptide (a
possible k-mer that never appears in the database). It counts the windows (k residues in a row
inside one protein, all among the 20 standard amino acids) and the nullpeptides at that k without
the Rust counter, and compares both with the tables. When all are equal it writes one row per
alphabet to nullpeptides_numpy_check.tsv: both counts and the first 20 nullpeptides. The report
quotes the result. When a count differs, nothing is written. Rows of a database that is not
named in --fasta are kept.

In the first_nullpeptides column each letter is the first amino acid of its group in
alphabets_24.tsv and stands for the whole group: for hp_lehninger2, A is any hydrophobic and C
any polar residue.

Only for human and swissprot: the whole file is held in memory (2.8 GB for Swiss-Prot).

Example, on the two files the committed Human and Swiss-Prot counts were made from:
    python scripts/kmer_occupancy_check_nullpeptides.py \
        --fasta human=~/data/uniprot/2026_04/UP000005640_9606.fasta.gz \
        swissprot=~/data/uniprot/2026_04/uniprot_sprot.fasta.gz
"""

import argparse
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import screed

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from kmer_occupancy_run import (  # noqa: E402
    DEFAULT_ALPHABETS,
    TABLES,
    read_alphabets,
    read_tsv,
    refuse_old_names,
    sha256,
)

SMALL_DATABASES = ["human", "swissprot"]
COLUMNS = [
    "database",
    "fasta_sha256",
    "alphabet",
    "k",
    "n_windows",
    "n_nullpeptides",
    "first_nullpeptides",
]
SKIP = (
    255  # marks a residue that is not one of the 20, and the gap between two proteins
)
CHUNK = 8 << 20


def read_residues(path):
    """Every residue as one array, with '>' between proteins."""
    with screed.open(str(path)) as records:
        text = ">".join(r.sequence for r in records) + ">"
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8)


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
    p.add_argument(
        "--fasta",
        nargs="+",
        action="extend",
        required=True,
        metavar="DATABASE=FASTA",
    )
    p.add_argument("--results", type=Path, default=REPO / "results/kmer_occupancy")
    p.add_argument("--alphabets-file", type=Path, default=DEFAULT_ALPHABETS)
    p.add_argument("--threads", type=int, default=4, help="0 means all cores")
    args = p.parse_args(argv)
    if args.threads < 0:
        p.error("--threads must be 0 or more")
    fastas = {}
    for item in args.fasta:
        db, _, path = item.partition("=")
        path = Path(path).expanduser()
        if db not in SMALL_DATABASES or not path.is_file():
            p.error(
                f"{item!r}: write human=FASTA or swissprot=FASTA, with a file that exists"
            )
        fastas[db] = path

    refuse_old_names(args.results, [*TABLES, "nullpeptides_numpy_check.tsv"])
    tables = {
        (r["database"], r["alphabet"], r["k"]): r
        for r in read_tsv(args.results / "kmer_occupancy.tsv")
    }
    first = {
        (r["database"], r["alphabet"]): r["k_first_nullpeptide"]
        for r in read_tsv(args.results / "kmer_occupancy_summary.tsv")
    }
    alphabets = read_alphabets(args.alphabets_file)
    rows = []
    differ = []
    for db, path in fastas.items():
        if not any(d == db for d, _ in first):
            sys.exit(f"{db} is not in the tables in {args.results}")
        residues, digest = read_residues(path), sha256(path)

        def check(alphabet):
            name, _n, classes = alphabet
            groups, k = classes.split(), first.get((db, name), "NA")
            if k == "NA":  # not merged, or counting stopped before a k-mer was missing
                return None
            n_windows, missing = count(residues, groups, int(k))
            want = tables[db, name, k]
            if [n_windows, len(missing)] != [
                int(want["n_windows"]),
                int(want["n_nullpeptides"]),
            ]:
                differ.append(f"{db} {name}")
            words = " ".join(spell(m, groups, int(k)) for m in missing[:20])
            return [
                db,
                digest,
                name,
                k,
                n_windows,
                len(missing),
                words,
            ]

        with ThreadPool(args.threads or None) as pool:
            rows += [r for r in pool.map(check, alphabets, chunksize=1) if r]
    out = args.results / "nullpeptides_numpy_check.tsv"
    if not rows:
        sys.exit(
            f"no alphabet has a nullpeptide, so nothing was checked; {out} not changed"
        )
    print(f"{len(rows) - len(differ)} of {len(rows)} equal the tables")
    if differ:
        print(
            f"differ: {', '.join(sorted(differ))}; {out} not changed", file=sys.stderr
        )
        return 1
    if out.exists():
        rows += [
            [r[c] for c in COLUMNS]
            for r in read_tsv(out)
            if r["database"] not in fastas
        ]
    rows.sort(key=lambda r: SMALL_DATABASES.index(r[0]))
    lines = ["\t".join(map(str, r)) for r in [COLUMNS, *rows]]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
