"""Run the k-mer occupancy counter on one protein database.

For one database FASTA this runs `kmer_occupancy windows` once (n_windows for k = 1..64,
the 20 residue counts, non-standard residues, records), then `kmer_occupancy count` once
per alphabet. Outputs go to <outdir>/<database>/:

    windows.tsv                 output of `windows`
    count_<alphabet>.tsv        output of `count`
    log_<alphabet>.tsv          run time and speed of `count`
    input.tsv                   database, release, FASTA path, sha256, bytes

The same script runs on the laptop (Swiss-Prot, human) and inside the Sherlock jobs
(UniRef50/90/100, one alphabet per job via --alphabets).

Example:
    python scripts/kmer_occupancy_run.py --database swissprot --release 2026_03 \
        --fasta ~/data/uniprot/uniprot_sprot.2026_03.fasta.gz --max-bits 34359738368
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BIN = REPO / "tools/kmer_occupancy/target/release/kmer_occupancy"
DEFAULT_ALPHABETS = REPO / "tools/kmer_occupancy/alphabets_24.tsv"
DEFAULT_OUT = REPO / "results/kmer_occupancy/raw"


def read_alphabets(path):
    """Return a list of (alphabet, n_letters, classes) from alphabets_24.tsv."""
    rows = []
    with open(path) as f:
        lines = [x for x in f if not x.startswith("#")]
    header = lines[0].rstrip("\n").split("\t")
    assert header == ["alphabet", "n_letters", "classes"], header
    for line in lines[1:]:
        name, n, classes = line.rstrip("\n").split("\t")
        rows.append((name, int(n), classes))
    return rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--database",
        required=True,
        help="swissprot | human | uniref50 | uniref90 | uniref100",
    )
    p.add_argument(
        "--release",
        required=True,
        help="release label written to the tables, e.g. 2026_03",
    )
    p.add_argument("--fasta", required=True, type=Path)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--alphabets-file", type=Path, default=DEFAULT_ALPHABETS)
    p.add_argument(
        "--alphabets", nargs="*", help="only these alphabets (default: all 24)"
    )
    p.add_argument(
        "--max-bits", type=int, default=1 << 35, help="total bitmap bits per count run"
    )
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    p.add_argument(
        "--skip-sha256",
        action="store_true",
        help="do not hash the FASTA (slow on UniRef)",
    )
    p.add_argument("--windows-only", action="store_true")
    args = p.parse_args(argv)

    out = args.outdir / args.database
    out.mkdir(parents=True, exist_ok=True)
    fasta = args.fasta.expanduser().resolve()

    info = out / "input.tsv"
    if not info.exists():
        digest = "not_computed" if args.skip_sha256 else sha256(fasta)
        home = Path.home()
        shown = (
            f"~/{fasta.relative_to(home)}" if fasta.is_relative_to(home) else str(fasta)
        )
        info.write_text(
            "database\trelease\tfasta\tsha256\tbytes\n"
            f"{args.database}\t{args.release}\t{shown}\t{digest}\t{fasta.stat().st_size}\n"
        )

    windows = out / "windows.tsv"
    if not windows.exists():
        tmp = windows.with_suffix(".tsv.partial")
        run(
            [
                args.bin,
                "windows",
                "--fasta",
                fasta,
                "--out",
                tmp,
                "--threads",
                args.threads,
            ]
        )
        os.replace(tmp, windows)
    if args.windows_only:
        return 0

    alphabets = read_alphabets(args.alphabets_file)
    if args.alphabets:
        known = {a[0] for a in alphabets}
        missing = set(args.alphabets) - known
        if missing:
            sys.exit(f"unknown alphabets: {sorted(missing)}")
        alphabets = [a for a in alphabets if a[0] in set(args.alphabets)]

    for name, _n, classes in alphabets:
        target = out / f"count_{name}.tsv"
        if target.exists():
            print(f"{target} exists, skipping", flush=True)
            continue
        tmp = target.with_suffix(".tsv.partial")
        t0 = time.time()
        run(
            [
                args.bin,
                "count",
                "--fasta",
                fasta,
                "--alphabet-name",
                name,
                "--classes",
                classes,
                "--windows",
                windows,
                "--max-bits",
                args.max_bits,
                "--threads",
                args.threads,
                "--out",
                tmp,
                "--log",
                out / f"log_{name}.tsv",
            ]
        )
        os.replace(tmp, target)
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
