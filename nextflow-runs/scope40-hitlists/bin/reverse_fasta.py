#!/usr/bin/env python3
"""Write every sequence of a FASTA file backwards, header unchanged.

A reversed protein keeps its length and its amino acid counts, and its runs of repeated
or similar residues, but it is not a relative of anything. Searching reversed queries
against the real set therefore says how many hits a search gives by chance.

Each sequence is written on one line. After writing, the output is read back and checked
against the input: same number of records, same headers in the same order, same lengths,
and each sequence equal to the input read backwards. Any difference exits non-zero.

Usage: reverse_fasta.py --input in.fa --output out.fa
"""

import argparse
import sys


def parse_fasta(path):
    """Yield (header, sequence) pairs. The header is the whole line after '>'."""
    header, chunks = None, []
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:], []
            elif header is None:
                if line.strip():
                    raise ValueError(f"{path}: sequence text before the first header")
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def reverse_fasta(src, dst):
    """Write src reversed to dst. Returns the number of records written."""
    n = 0
    with open(dst, "w") as out:
        for header, seq in parse_fasta(src):
            out.write(f">{header}\n{seq[::-1]}\n")
            n += 1
    return n


def check(src, dst):
    """List of differences between src and dst read back; empty when dst is src reversed."""
    problems = []
    before, after = list(parse_fasta(src)), list(parse_fasta(dst))
    if len(before) != len(after):
        return [f"{len(before)} records in, {len(after)} out"]
    if not before:
        return ["no records in the input"]
    for (h_in, s_in), (h_out, s_out) in zip(before, after):
        if h_in != h_out:
            problems.append(f"header changed: {h_in!r} -> {h_out!r}")
        elif len(s_in) != len(s_out):
            problems.append(f"{h_in}: length {len(s_in)} in, {len(s_out)} out")
        elif s_in[::-1] != s_out:
            problems.append(f"{h_in}: output is not the input read backwards")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    n = reverse_fasta(a.input, a.output)
    problems = check(a.input, a.output)
    if problems:
        for p in problems[:20]:
            print(p, file=sys.stderr)
        print(f"{len(problems)} problem(s) in {a.output}", file=sys.stderr)
        sys.exit(1)
    print(f"{n} sequences reversed into {a.output}")


if __name__ == "__main__":
    main()
