#!/usr/bin/env python3
"""Write the FASTA records whose IDs are listed, in the FASTA's order; stop if any is missing."""
import argparse
import os
import sys


def records(path):
    name, seq = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:].split()[0], []
            elif line:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = [x for x in open(a.ids).read().split() if x]
    if len(set(want)) != len(want):
        sys.exit("subset_fasta.py: duplicate IDs in the list")
    want = set(want)
    seen = set()
    part = f"{a.out}.{os.getpid()}.part"  # renamed at the end, so a.out is always whole and checked
    with open(part, "w") as out:
        for name, seq in records(a.fasta):
            if name in want:
                if name in seen:
                    sys.exit(f"subset_fasta.py: {name} twice in the FASTA")
                seen.add(name)
                out.write(f">{name}\n{seq}\n")
    missing = want - seen
    if missing:
        sys.exit(f"subset_fasta.py: {len(missing)} IDs not in the FASTA, e.g. {sorted(missing)[0]}")
    os.replace(part, a.out)
    print(f"wrote {len(seen)} records", file=sys.stderr)


if __name__ == "__main__":
    main()
