#!/usr/bin/env python3
"""Write every sequence of a protein FASTA backwards: a chance control for a search.

  reverse_fasta.py --input in.fa --output out.fa

A reversed protein has the same residues and the same length as the real one, and the same
runs of repeated residues, but evolution did not make it (the reversed decoys of
mass-spectrometry searches). Hits of reversed queries against the real database are
therefore counted as chance.

Each header is written unchanged, so SCOP labels still join onto the hits. Sequences are
written 60 residues per line, the layout of the shuffled-query FASTA
(nextflow-runs/scope40-lowcomplexity-null/bin/shuffle_fasta.py).

The output is read back before the script ends. It exits 1 if the number of records
differs from the input, or if any header or sequence length changed, or if any sequence is
not the exact reverse of its input.
"""

import argparse
import sys

LINE_WIDTH = 60


def parse_fasta(path):
    """Yield (header, sequence) pairs. The header is the whole line after '>'."""
    header, chunks = None, []
    with open(path) as handle:
        for line in handle:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:], []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def write_reversed(src, dst):
    """Write src's records to dst with each sequence reversed. Returns the input records."""
    records = []
    with open(dst, "w") as out:
        for header, seq in parse_fasta(src):
            records.append((header, seq))
            backwards = seq[::-1]
            out.write(f">{header}\n")
            for i in range(0, len(backwards), LINE_WIDTH):
                out.write(backwards[i : i + LINE_WIDTH] + "\n")
    return records


def check(records, dst):
    """Problems found when comparing the written file with the input records (empty = none)."""
    written = list(parse_fasta(dst))
    if len(written) != len(records):
        return [f"{len(records)} records in, {len(written)} out"]
    problems = []
    for (header, seq), (out_header, out_seq) in zip(records, written):
        name = (header.split() or [repr(header)])[0]
        if out_header != header:
            problems.append(f"header changed: {header!r} -> {out_header!r}")
        elif len(out_seq) != len(seq):
            problems.append(f"{name}: length {len(seq)} in, {len(out_seq)} out")
        elif out_seq[::-1] != seq:
            problems.append(f"{name}: output is not the reverse of the input")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="FASTA to read")
    parser.add_argument("--output", required=True, help="FASTA to write, sequences reversed")
    args = parser.parse_args(argv)

    records = write_reversed(args.input, args.output)
    if not records:
        print(f"FATAL: no FASTA record in {args.input}", file=sys.stderr)
        return 1
    problems = check(records, args.output)
    if problems:
        for p in problems[:10]:
            print(f"FATAL: {p}", file=sys.stderr)
        if len(problems) > 10:
            print(f"FATAL: and {len(problems) - 10} more", file=sys.stderr)
        return 1
    n_same = sum(seq == seq[::-1] for _, seq in records)
    print(f"{len(records)} sequences reversed; {n_same} read the same in both directions",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
